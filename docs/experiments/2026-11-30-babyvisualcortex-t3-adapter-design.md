# 설계 문서: BabyVisualCortex 발달형 시각 인코더 + Phase-Gated T(3) 어댑터 (Track B-2)

- **일시**: 2026-11-30 (월)
- **담당**: D (승준, `@5Color`)
- **상태**: 설계안 (코드 미착수). 이 문서를 쓰는 동안 코드는 한 줄도 수정하지 않았다.
- **범위**: 12/18 캡스톤(`Recycling_RobotArm`)의 시각·정책 경로. arXiv 논문 작업은 보류한다.
- **원칙**: 중간 단계에서 ResNet-18을 실기에 올리지 않는다. 시뮬레이션에서 BVC와 T(3) 어댑터를 완성하고 검증한 뒤, 이번 주 후반~다음 주 초에 Raspberry Pi 5 / SO-101 실기로 바로 넘어간다.
- **보존 규칙**: `drawing-vla` CLAUDE.md 1절을 따른다. v3.0/v3.1 추적 파일, `_locked.json`, `vision/weights/dtra_bank.npz`, `dtra_cinema_visuomotor_v31.pt`는 수정하지 않는다. 기존 Step 3 패키지(`dtra_cinema_orf_trunk_opset17.onnx`, `dtra_cinema_analytic_pool.npz`)도 폴백용으로 그대로 둔다. 새 산출물은 모두 새 파일명으로 만든다.

---

## 0. 한눈에 보기

| 항목 | 현재 (Step 3, ResNet-18) | 목표 (BVC + T(3)) |
|---|---|---|
| 시각 트렁크 | ImageNet ResNet-18 L1-L3, 듀얼캠 약 0.91 GMAC | 고정 Stage 0 + 경량 Stage 1, 듀얼캠 목표 ≤ 0.12 GMAC |
| 인지 ONNX 크기 | 39.34 MB (1개 그래프, ResNet 약 11 MB + ORF·Key·CMC 상수 약 28 MB) | BVC 그래프 **2~5 MB** + ORF 헤드(NumPy 또는 별도 ONNX, 3.3절 표 참조) |
| 컵 위치 | `Cam1TopCupDetector`(색도 배경차 + 3×2 아핀) → 손으로 만든 IK 픽업 궤적 + Mode B RLS로 오프셋 보정 | BVC 배측 중심점 + 3×3 호모그래피 → **T(3) 어댑터가 정책 출력을 정확히 이송**. RLS는 동역학 잔차 전용으로 남김 |
| 조명 강건성 | 복합 교란·RLS 없음 SR 0% (n=4) | Stage 0 분할 정규화 + 복측 VICReg 증강 불변성 |
| 폴백 | — | `vision/config.yaml`의 `perception.trunk: resnet18` 한 줄로 기존 패키지 쌍 복귀 |

---

## 1. 현재 구조 점검 (실측)

### 1.1 시뮬레이터 `vision/sim/cinema_recycling_env.py` (`CinemaRecyclingSimEnv`, 1,203줄)

- **MJCF 생성 방식**: `build_cinema_mujoco_xml(cfg, hook_mode, cup_xy_offset, spawn_popcorn_on_pickup, include_liquid)`가 `reset()`마다 XML 문자열을 새로 만들어 `MjModel.from_xml_string`으로 올린다. timestep 2 ms, `implicitfast`, elliptic cone, `noslip_iterations=3`.
- **⚠️ `vision/sim/mjmodel.xml`(302줄)은 낡은 덤프다.** 모델명이 `cinema_recycling_so101_cupclaw_v4`이고 카메라 포즈가 현재 코드와 다르다(예: `cam1_top pos="0.26 0.02 0.82"` ↔ 코드 `pos="-0.02 0.07 0.88"`). 저장소 어디에서도 참조하지 않는다. BVC 데이터 생성에 쓰면 안 된다.
- **장면 구성**(`cinema_sim_config.yaml`): 컨베이어 픽업점 `o = (0.045, 0.340)`, 벨트 상면 z = 0.075 m. 컵은 Ø95/Ø64 × 165 mm 16-stave 중공 원뿔대로, **불투명 CGV 빨강** `rgba 0.83 0.13 0.12 1`이다. 뚜껑은 반투명(`alpha 0.72~0.88`), 빨대는 검정. 액체 구체 12개(66 g), 팝콘통은 OOD로 상류에 둔다. 걸쇠 모드는 `daiso_l_hook` / `custom_lidcatch` 두 가지다.
- **카메라**: `cam1_top`(고정 상단, fovy 58), `cam2_wrist`(그리퍼 바디에 부착, fovy 65), `cam3_workzone`(고정, fovy 52), `cinema_hero`(시각화용). 관측 렌더는 `render_size=128`(정사각).
- **관측** `get_obs()`: `agentview_rgb = cam1_top`, `eye_in_hand_rgb = cam2_wrist`(uint8 128×128×3), `proprio`(12)는 `[claw_xyz(3), gripper_rad, skill_phase, lid_unlatched, q6(6)]`.
- **스킬 4개** `SKILL_SPECS`: `pick_cup_from_conveyor` → `hook_strip_and_glide_through` → `pour_liquid_along_arc` → `toss_cup_and_fast_return`. 전문가 궤적은 `build_expert_skill_waypoints()`가 `solve_ik_claw`(MuJoCo Jacobian DLS)로 웨이포인트를 만들고 코사인 보간한다. **픽업 웨이포인트만 컵 위치 `(cx, cy)`에 상대적**이다(`cx-0.088`, `cx-0.038`, `cx-0.001`, 리프트 `cx-0.025, cy-0.005, z=0.228`). 나머지 세 스킬은 **월드 고정 좌표**(걸쇠·액체통·종이컵통 위치)다. Phase-Gated T(3) 설계는 이 비대칭에 그대로 맞춘다.
- **행동 공간**: 관절 위치 목표 `q_cmd`(6)이고 정책 출력은 `ACTION_SCALE_SO101 = [1.92, 1.75, 1.69, 1.66, 2.84, 1.75]`로 나눈 정규화 값이다. 즉 **데카르트 공간이 아니다**. T(3) 이송은 관절 공간으로 다시 옮겨야 한다(2.5절).
- **컨베이어 도착** `_simulate_conveyor_arrival()`: 동역학 구동이 아니라 40스텝 qpos 텔레포트 슬라이드(+0.095 m → 0)와 15스텝 정착으로 처리한다. 공통 운명(common fate) 신호로 쓸 수 있는 프레임 시퀀스는 이 40스텝이다.
- **조명·외란 API는 환경 클래스에 없다.** 기존 벤치마크는 `perturb_camera_rgb`(RGB 후처리: 밝기 배율, 틴트, 가우시안 노이즈)와 `apply_runtime_physics_perturbation`(메모리 내 `MjModel` 마찰·kp 수정)으로 파일 수정 없이 외란을 넣는다. BVC 도메인 랜덤화도 같은 방식으로 `model.light_*`, `model.geom_rgba`, `model.mat_*`를 메모리에서 바꾼다(환경 파일 무수정).
- **GT 마스크 가능성 실측**: `mujoco.Renderer.enable_segmentation_rendering()`이 정상 동작하고, 128² 렌더 1회에 약 **12.3 ms** 걸린다. `reset(conveyor_approach=True)` 직후 픽셀 점유율은 다음과 같다.

  | 카메라 | 팔(`base` 하위 바디) | 컵 | 뚜껑+빨대 |
  |---|---:|---:|---:|
  | `cam1_top` | 4.9 % | **0.3 %** | 1.7 % |
  | `cam2_wrist` | 9.1 % | 5.3 % | 6.6 % |
  | `cam3_workzone` | 14.8 % | 11.6 % | 14.8 % |

  → **상단 카메라에서는 컵이 거의 뚜껑으로 가려진다.** 128²에서 컵과 뚜껑을 합쳐 약 330 px이다. 그래서 상단 중심점 문제는 사실상 "반투명 뚜껑의 중심점" 문제다. 투명 에지 우회로(2.2절)가 꼭 필요한 이유가 여기 있다. 상단 128² 기준 해상도는 뚜껑 높이(z ≈ 0.243 m)에서 약 5.5 mm/px다.

### 1.2 ONNX 그래프 실측 (onnxruntime 1.32.0, CPUExecutionProvider)

`onnx` 파이썬 패키지는 로컬에 없어서 `onnxruntime`의 세션 메타데이터로 입출력을 확인했고, 더미 입력으로 실제 실행해 shape을 검증했다.

**`vision/models/dtra_cinema_orf_trunk_opset17.onnx`** (39,338,913 B, producer = pytorch)

| 방향 | 이름 | shape | dtype | 의미 |
|---|---|---|---|---|
| in | `agentview_f32` | `[1, 3, 128, 128]` (정적 배치 1) | float32 | **0~255 범위 RGB**. 그래프 안에서 `/255`와 ImageNet mean/std 정규화를 한다 |
| in | `eye_in_hand_f32` | `[1, 3, 128, 128]` | float32 | 손목 캠, 위와 동일 |
| in | `proprio` | `[1, 12]` | float32 | 원시 proprio. 그래프 안에서 `proprio_scale`을 곱한다 |
| out | `phi_orf` | `[1, 1024]` | float32 | `FrozenORFTrunk` `[cos u_vis, sin u_vis, cos u_jnt, sin u_jnt] * orf_norm` |
| out | `p_scaled` | `[1, 12]` | float32 | `proprio * proprio_scale` |
| out | `key_vis` | `[1, 64]` | float32 | 자석 키 시각 분기(L2 정규화) |
| out | `cmc_vis` | `[1, 256]` | float32 | Leaf CMC 시각 서명(L2 정규화) |

- 크기 분해(코드에서 역산했고 실측 바이트와 일치): ResNet L1-L3 약 2.78 M 파라미터(약 11.1 MB), `w_vis_orf` 10240×256, `w_jnt_orf` 10252×256, `w_key_vis` 2560×64, `w_rerank` 6400×256 합계 약 7.05 M(약 28.2 MB). **크기의 70 %는 ResNet이 아니라 `multiscale_grid`의 ORF·CMC 상수다.** BVC로 바꿔도 이 상수를 같은 그래프에 두면 "2~5 MB"는 달성할 수 없다(3.3절에서 해결).
- Cinema 풀 메타(`dtra_cinema_analytic_pool.npz`): `pool_mode = multiscale_grid`, `m_dim 1024`, `rank 32`, `num_cp 8`, `horizon 16`, `action_dim 6`, `k_max 32`, **활성 셀 4개(스킬당 1셀, 서브셀 분기·`sparse_myelin` 없음, `predecessor_cell` 전부 null)**. `w_key_vis`와 `w_rerank`는 npz에 없고 ONNX 상수로만 존재한다.

**`vision/models/dtra_visual_encoder_opset17.onnx`** (44,700,475 B) — `DTRAVisionRouter` 전용

| 방향 | 이름 | shape | 의미 |
|---|---|---|---|
| in | `img_main` | `[1, 3, 128, 128]` | **이미 ImageNet 정규화된** float(전처리는 `preprocess_bgr_to_norm_nchw`에서 함) |
| out | `vis_gap` | `[1, 512]` | ResNet-18 layer4 GAP |
| out | `vis_cmc` | `[1, 512]` | layer3 GAP(256) + DoG(256) |

→ **ResNet은 두 곳에 있다.** (a) 정책 인지 그래프, (b) `cam3` OOD 라우터 그래프. "실기에 ResNet-18 미투입"을 지키려면 둘 다 BVC로 바꿔야 한다(2.4절).

**CPU 지연 재측정 (오늘, 이 Windows x86 노트북, 위 ResNet 정책 그래프 단독, warmup 10 / iters 100)**

| `intra_op_num_threads` | p50 | p90 |
|---:|---:|---:|
| 1 | **46.34 ms** | 49.39 ms |
| 4 | **13.15 ms** | 13.88 ms |

- Step 3 기록값(`onnx_dualcam_perception_p50_ms = 5.55`)과 비교하면 같은 기계, 같은 그래프에서 **2.4배** 차이가 난다. Step 3 JSON 안에서도 실행마다 평균이 5.84 ms에서 11.84 ms까지 흔들린다. 통합 테스트의 `total_step_ms < 10 ms` 실패(약 9.7 ms)는 **전원 모드·발열·백그라운드 부하 같은 기계 상태 분산과 맞아떨어진다.** 다만 패치 전 코드로 대조하지는 않았으므로 아직 "가설"이다.
- 1스레드에서 46 ms가 나온다는 것은 **Pi 5에서 ResNet 듀얼캠을 쓰면 수십 ms대가 될 가능성이 높다**는 근거다(Pi 5 실측은 아직 없음). BVC로 바꿔야 하는 가장 큰 정량 근거다.

### 1.3 엣지 런타임 `drawing-vla/dtra/core/onnx_edge_runtime.py`

| 심볼 | 위치 | 시그니처·역할 |
|---|---|---|
| `EdgeStaticOrganRuntime.from_package` | L693 | `(onnx_path, pool_npz_path, intra_op_num_threads=4, providers=None)` → `.npz`(`allow_pickle=False`)에서 `StaticCellPool`·라우터·기저 은행 복원 |
| `extract_perception_onnx` | L274 | `(av_nchw, eih_nchw, prop_single)` → `(phi_orf, p_sc, key_vis, cmc_vis, onnx_ms)`. ONNX 입력 이름 세 개가 하드코딩돼 있다 |
| `step_from_perception` | L391 | `(phi_orf, p_sc, key_vis, cmc_vis, prop_single, lang_single, apply_hysteresis)` → `(traj (16,6), sel, info)`. myelin 핸드오프 → `x_q = l2(0.25 key_vis + 0.10 kp + 0.65 kl)` → `route_top_m_candidates` → CMC 재순위 → `base_cp + u_vec @ A_pool[sel]` → B-spline |
| `step` | L496 | `extract_perception_onnx` + `step_from_perception`, `total_step_ms` 기록 |
| `online_write_mode_b` | L565 | 물리 센서 잔차(`joint_delta_norm`, `gripper_force_deficit_n`, `servo_lag_norm`)로 `GatedDirectionalRLS.update_cell` 실행 |
| `episode_snap_back` | L611 | 에피소드 상태(δz, trace, 불응기, 히스테리시스)를 exact 0으로 되돌림 |
| `export_analytic_policy_package` | L1028 | `resnet_l1_l3_trunk: Optional[nn.Module]` **주입 지점**(L1213~1217). 래퍼 `_StaticDualCamORFPerceptionONNX`(L1102)가 forward 안에서 **ImageNet 정규화를 하드코딩**한다(L1170) |

**결합 전략**: `EdgeStaticOrganRuntime`을 **상속**하고 `extract_perception_onnx`만 오버라이드한다(BVC 그래프 + ORF 헤드). 그러면 `step`, `step_from_perception`, RLS, 스냅백을 **한 줄도 바꾸지 않고** 재사용한다. 출력 계약 `(phi_orf[1,1024], p_scaled[1,12], key_vis[1,64], cmc_vis[1,256])`도 그대로다.

### 1.4 `FrozenORFTrunk` (`analytic_organ_core.py` L331~495)

- 입력은 카메라별 `(B, 256, 8, 8)` 특징 맵 두 개다. `pool_visual(fa, fe)`(L466): `multiscale_grid`는 카메라당 `[0.75·l2(avg 2×2) , l2(avg 4×4 of centered)]` = 20C = 5120, 듀얼캠이면 `vis_dim = 10240`. `spatial_softmax`는 카메라당 `[w_e·E[x], w_e·E[y], l2(GAP)]` = 3C, 듀얼캠이면 `vis_dim = 1536`.
- `forward_orf(fa, fe, proprio)`(L476): `u_vis = v_vis @ w_vis_orf`, `z_jnt = l2([v_vis, 0.7·p_unit])`, `u_jnt = z_jnt @ w_jnt_orf`, `phi = [cos, sin, cos, sin] / sqrt(M/2)`. **이미 100 % NumPy다.**
- **호환 조건**: 풀링 단계에서 모두 L2 정규화하므로 입력 특징의 절대 스케일은 상관없다. 그러나 (i) 정확히 `256 × 8 × 8`, (ii) 카메라별 독립 맵, (iii) `spatial_softmax` 모드라면 채널 GAP가 0 이상(ReLU 이후)이어야 한다. BVC 출력은 이 세 가지를 맞춘다.

### 1.5 비전 라우터·사전학습·Step 2 스케일

- `vision/dtra_adapter.py`의 `DTRAVisionRouter`(L155): `onnx_path`가 있으면 ORT(`img_main → vis_gap, vis_cmc`), 없으면 torchvision ResNet-18을 쓴다. `predict()`는 슬롯별 exemplar 최대 코사인 0.85 + 키 0.15로 점수를 내고, `U_geom = 1 - max_exemplar_cos ≥ 0.32`이면 `OTHER_TRASH`로 판정한다. 컵 중심은 `estimate_cup_center`(Canny + 최대 윤곽)로 따로 낸다. 작업 트리에 미커밋 수정 4줄(`git diff --stat`)이 있다.
- `vision/sim/pretrain_dtra_cinema.py`: `--engine analytic_onnx` 경로(`run_analytic_onnx_edge_pipeline`, L820)가 Step 3 패키지를 생성하고 Gate 4를 검증한다. `_Cam1OverheadHomographyDetector`(L590)와 `_build_camera_pickup_traj_edge`(L632)는 Step 2의 `Cam1TopCupDetector`/`build_camera_guided_pickup_traj`를 복제한 것이다. "호모그래피"라고 부르지만 실제로는 6점 최소제곱 **3×2 아핀**이다.
- `benchmark_step2_cinema_rls.py`: `CINEMA_PROPRIO_SCALE = [5,5,5, 1.5, 4.5, 1, 1,1,1,1,1,1]`(L78), `ACTION_SCALE_SO101 = [1.92, 1.75, 1.69, 1.66, 2.84, 1.75]`(L82), `SKILL_STEP_BUDGETS = [46, 64, 66, 80]`. `PerturbationSpec`에 `illum_scale`, `warm_tint`, `noise_sigma`, `servo_kp_scale`, `cup_friction_scale`, `belt_speed_factor`가 있다.
- **Step 3 기준 SR**(`step3_edge_onnx_pi5_readiness.json`): 공칭 full pipeline **50 %**(n=4), 복합 교란에서 RLS 없이 **0 %**, Mode B RLS로 **25 %**(core 5-stage 75 %, 픽업 100 %). 표본이 n=4라 신뢰구간이 매우 넓다. BVC 비교 기준선은 **같은 시드로 n ≥ 20에서 다시 측정**해야 한다(3절).

### 1.6 점검에서 나온 리스크·갭

1. 시뮬 컵은 불투명 빨강 하나뿐이다. **투명 PET 컵과 흰/크래프트 종이컵 변형이 없다**(메모리 내 `geom_rgba`/재질 랜덤화로 추가). MuJoCo는 굴절과 커스틱을 렌더링하지 못하고 알파 블렌딩만 한다. 그래서 투명 컵의 sim-to-real 격차가 가장 크다. 대응: Stage 1 학습 신호를 **라벨 없는 자기지도**로 설계해 실기에서 그대로 재학습할 수 있게 한다.
2. 상단 캠에서 컵은 0.3 %(약 49 px)만 보인다. 중심점은 뚜껑 평면(z ≈ 0.243 m) 기준으로 잡고 호모그래피도 그 평면에서 보정한다.
3. 정책 행동이 관절 공간이다. T(3) 이송에는 **NumPy SO-101 FK/Jacobian**이 필요하고 MuJoCo `site_xpos`와 패리티를 검증해야 한다. 실기 캘리브레이션 오프셋은 `arm/` 담당과 공유해야 한다(**팀 합의 필요**).
4. 셀 풀(`npz`)은 트렁크 특징에 묶여 있다. **트렁크마다 별도 풀을 등록**해야 하고, 폴백은 `(onnx, npz)` 쌍 단위로 바꾼다.
5. `cam3` OOD 라우터도 ResNet-18(44.7 MB)이다. BVC 복측 임베딩용 라우터 뱅크를 **새 파일**로 만든다(`dtra_bank.npz`는 무수정).
6. `mjmodel.xml`은 낡았다(1.1절). 지연 측정값은 이 노트북에서 2.4배 흔들린다(1.2절). 측정 프로토콜을 고정해야 한다(3절 G7).

---

## 2. 구현 설계

### 2.0 데이터 흐름

```
 cam1_top / cam2_wrist RGB (1,3,128,128) 0..255           proprio(1,12), dq6(1,6)
          │                                                     │
 ┌────────▼───────── BVC ONNX (opset 17, 2~5 MB) ───────────────▼──────────────┐
 │ Stage 0 (고정, grad 0): Y/RG/BY → DoG·Gabor·색대립·투명에지 → 분할정규화 → E_t │
 │   Leaky trace  S_t = α S_{t-1} + (1-α) E_t   (상태 텐서 in/out)               │
 │ Stage 1 (동결): 공유 트렁크 → ① 재구심 M_self(proprio FiLM 바디스키마)        │
 │                              → ② 객체성 M_obj ⊙ (1-M_self)  (외구심)           │
 │                              → ③ 배측 Spatial-Softmax K=8 키포인트 (u,v,conf)  │
 │                              → ④ 복측 임베딩 v(128)                             │
 │ Stage 2 인터페이스: 고정 직교 1×1 투영 → ReLU → z_map (1,256,8,8) ×2 캠         │
 └──────┬───────────────────────────────┬──────────────────────────────────────┘
        │ fa, fe (1,256,8,8)            │ dorsal_uv_av[0], conf
        │                               ▼
        │                 T(3) 추정: t̂ = H·(u,v) − c_nom  (z=0, yaw 무시)
        │                 Phase Gate g ∈ {0,1}: 셀 frame 태그 · 파지 래치 · conf
        │                               │
        ▼                               ▼  p̃ = proprio with claw_xyz − g·t̂
 ORF 헤드 (NumPy, FrozenORFTrunk.forward_orf + key/CMC 투영) → phi_orf, p_sc, key_vis, cmc_vis
        │
 EdgeStaticOrganRuntime.step_from_perception (무수정) → traj (16,6) 정규화 관절
        │
 T(3) 관절공간 이송: q' = q + g·Δq,  Δq = DLS-IK(FK(q) + t̂) − q   (pan, lift, elbow, wrist_flex)
        │
 SO-101 position targets × ACTION_SCALE_SO101
```

### 2.1 파일 배치 (모두 신규 파일, 기존 파일 무수정)

| 저장소 | 경로 | 내용 | 런타임 torch 의존 |
|---|---|---|---|
| drawing-vla | `dtra/core/baby_visual_cortex.py` | `RetinaStage0`(고정 필터), `SensorimotorStage1`(트렁크와 4개 헤드), `BabyVisualCortex`(Stage 0+1+인터페이스), 손실 함수, `export_bvc_onnx()` | 학습·내보내기만 |
| drawing-vla | `dtra/core/bvc_edge_runtime.py` | `EdgeBVCOrganRuntime(EdgeStaticOrganRuntime)`: `extract_perception_onnx` 오버라이드, trace 상태 보유, NumPy ORF 헤드, `from_bvc_package()` | 없음 (NumPy + ORT) |
| drawing-vla | `dtra/core/t3_phase_gated_adapter.py` | `PhaseGatedT3Adapter`: 호모그래피, 강건 T(3) 추정(`weighted_kabsch` 이식의 translation-only 분기), 게이트 상태기계, 관절공간 배치 DLS 이송 | 없음 (NumPy) |
| drawing-vla | `tests/test_baby_visual_cortex.py`, `tests/test_t3_phase_gated_adapter.py` | Stage 0 grad 0, ONNX 패리티, 출력 shape, 등변성, 게이트 전환 | — |
| Recycling | `vision/so101_kinematics_np.py` | MJCF 바디 체인에서 뽑은 SO-101 NumPy FK·Jacobian(배치). MuJoCo 패리티 테스트 포함 | 없음 |
| Recycling | `vision/sim/bvc_domain_rand.py` | 메모리 내 조명·컵 외관·그림자 랜덤화, 컵 변형(CGV 빨강 / 흰 종이 / 크래프트 / 투명 PET α 0.18~0.35) | 없음 |
| Recycling | `vision/sim/bvc_dataset_gen.py` | 1차 옹알이와 2차 컵 주행 데이터 생성. `.npz` 샤드(uint8 영상, proprio, dq, 평가용 seg GT) | 없음 |
| Recycling | `vision/sim/train_baby_visual_cortex.py` | Stage 1 1차/2차 학습, 수렴 판정, 동결, 내보내기 | 학습만 |
| Recycling | `vision/sim/eval_bvc_t3_gates.py` | 3절 G0~G7 게이트 일괄 평가 → `vision/sim/outputs/bvc_t3_gates_seed{N}.json` | 없음 |
| Recycling | `vision/tests/test_bvc_t3_edge.py` | BVC 패키지 통합 테스트(지연은 프록시 임계치로 분리) | — |
| Recycling | `vision/config.yaml` (**키 추가만**) | `perception.trunk: "bvc"` / `"resnet18"` 및 패키지 경로 쌍 | — |

- drawing-vla 코어 파일을 만들거나 고치면 이전처럼 `Recycling_RobotArm/vision/third_party/dtra/dtra/core/`에도 똑같이 복사한다.
- 새 산출물: `vision/models/dtra_cinema_bvc_opset17.onnx`, `vision/weights/dtra_cinema_bvc_pool.npz`(BVC 특징으로 다시 등록한 셀 풀과 ORF·Key·CMC 헤드 행렬), `vision/weights/dtra_bvc_router_bank.npz`(cam3 OOD 라우터), `vision/weights/bvc_stage1.pt`(학습 체크포인트, 실기 미배포).

### 2.2 Stage 0 — 선천 망막층 (고정 필터, 역전파 0)

모든 커널은 `register_buffer`로 등록하고 `nn.Parameter`는 0개다. 해석적으로 생성하며, 단위 테스트에서 `sum(p.numel() for p in stage0.parameters()) == 0`을 확인한다.

**입력 계약**: `x ∈ (B, 3, 128, 128)`, float32, 0~255(기존 ONNX 입력 계약과 같음). `_StaticDualCamORFPerceptionONNX`처럼 ImageNet 정규화된 텐서를 받는 경로에서는 첫 연산으로 고정 역정규화 `x·std + mean`을 넣는다(상수 폴딩됨).

| 단계 | 연산 | 출력 shape |
|---|---|---|
| 0-a 색공간 | `Y = 0.299R+0.587G+0.114B`, 로그 색대립 `RG = ln(R+1) − ln(G+1)`, `BY = ln(B+1) − ½[ln(R+1)+ln(G+1)]` | `(B,3,128,128)` |
| 0-b 명암 DoG (ON/OFF) | `Y`에 대해 σc/σs = 1.0/2.0와 2.0/4.0 (커널 9×9, stride 2), `ReLU(±DoG)` | 4 ch @64² |
| 0-c 방향 Gabor | 4방향(0, 45, 90, 135°) × 2스케일(λ = 4, 8 px, σ = 0.56λ, γ = 0.5) 짝·홀 쌍의 **에너지** `sqrt(even² + odd² + ε)` (복합세포) | 8 ch @64² |
| 0-d 색대립 | `RG`, `BY`에 σ = 1.5 가우시안 저역 → `ReLU(±·)` | 4 ch @64² |
| 0-e 투명 에지 우회로 | (i) 미세 LoG σ = 0.7의 `|·|`, (ii) 국소 대비 정규화 그래디언트 `|∇Y| / (μ_5×5(Y) + 8)`, (iii) 스펙큘러 하이라이트 `ReLU(Y − μ_9×9(Y) − 1.5·σ_9×9(Y)) · (1 − sat)`, (iv) 저채도 에지 `|∇Y| · (1 − sat)`. 색 채널을 거치지 않고 **배측 헤드로 직행하는 스킵 경로**로도 연결한다 | 4 ch @64² |
| 0-f 분할 정규화 | 채널군별 `E_c = r_c / (σ_g + Σ_{c'∈g} G_5×5 * |r_c'|)`, σ_g = 그룹 중앙값 상수(보정 시 1회 고정). 조명 배율 불변성의 핵심 | `E_t (B,20,64,64)` |
| 0-g Leaky Temporal Trace | `S_t = α·S_{t-1} + (1−α)·E_t`, α = 0.6(15 Hz 기준 시정수 약 130 ms). 과도 `T_t = mean_group |E_t − S_{t-1}|`(4군) | `S_t (B,20,64,64)`, `T_t (B,4,64,64)` |
| 0-h Stage 1 입력 | `cat(S_t, T_t)` | `(B,24,64,64)` |

- **ONNX 상태 처리**: 그래프는 무상태로 두고 `trace_av_in/out`, `trace_eih_in/out`(각 `(1,20,64,64)`, 약 320 KB)을 입출력 텐서로 노출한다. 런타임이 보관하다가 `episode_snap_back()`에서 0으로 초기화한다(기존 스냅백 규약과 같음).
- **연산량**: 고정 컨볼루션 합계 약 6~8 MMAC/이미지.

### 2.3 Stage 1 — 감각운동 발달 (오프라인 학습 후 동결)

> Zero-Autograd 범위: autograd는 **오프라인 BVC 발달 단계에서만** 쓴다(ImageNet ResNet 가중치를 오프라인 역전파로 만든 것과 같은 지위). 정책 코어(`AnalyticOrganPolicy`, 라우터, RLS)는 계속 `autograd_grad_updates = 0`이다. Stage 2 이후 BVC 전체가 동결되면 실기 런타임에는 torch가 없다.

#### 2.3.1 공유 트렁크 (깊이별 분리 conv, BN은 내보낼 때 conv에 폴딩)

| 층 | 연산 | 출력 |
|---|---|---|
| T0 | Conv 3×3, 24→32, s1, ReLU6 | `(B,32,64,64)` |
| T1 | DW 3×3 s2 + PW 32→48 | `(B,48,32,32)` = **P32** |
| T2 | DW 3×3 s1 + PW 48→48 (잔차) | `(B,48,32,32)` |
| T3 | DW 3×3 s2 + PW 48→96 | `(B,96,16,16)` |
| T4 | DW 3×3 s1 + PW 96→96 (잔차) | `(B,96,16,16)` = **P16** |

#### 2.3.2 헤드 4종

| 헤드 | 입력 | 구조 | 출력 |
|---|---|---|---|
| ① 재구심 `M_self` (바디스키마 forward model) | `f_q = [sin q6, cos q6, dq6/0.5]` (18) | **카메라별** MLP 18→128→256 → reshape `(16,4,4)` → 업샘플+conv ×3 → logits `(1,32,32)`. 정제: `r = Conv(cat(P32, σ(D_q)))`. 단, `dilate(σ(D_q) > 0.3)` 영역 안에서만 더한다 | `M_self (B,1,32,32)` |
| ② 외구심 객체성 `M_obj` | P32 + 업샘플 P16 + 0-e 투명 에지 스킵(avgpool→32²) | 3×3 conv 2층 → logit, 이어서 `M_obj = σ(·) ⊙ (1 − M_self)` | `(B,1,32,32)` |
| ③ 배측 (Spatial Softmax) | FPN-lite: P32 ⊕ up(P16) ⊕ 투명 에지 스킵 | 1×1 → K = 8 히트맵 `(B,8,32,32)` → 공간 소프트맥스(τ = 학습 스칼라, 초기 0.25) → `E[u], E[v] ∈ [−1,1]`, 집중도 `conf_k = (max p_k − 1/N)/(1 − 1/N)` (N = 32²)와 존재 logit | `dorsal_uv (B,8,2)`, `dorsal_conf (B,8)` |
| ④ 복측 | P16, `M_obj`를 16²로 내린 가중 풀링과 전역 GAP의 cat (192) | MLP 192→256→128 → `v (B,128)`. **학습 전용** 프로젝터 128→512→512(VICReg용, 내보내지 않음) | `ventral (B,128)` |

- 손목 캠 주의: 컵을 잡은 뒤에는 손목 캠에서 컵이 **자기 기인 운동**이 된다(재구심). 그래서 손목 캠 `M_self` 타깃은 그리퍼 상태(`q[5] < hold+0.1`)를 조건으로 컵 픽셀을 포함한다. T(3) 추정에는 **상단 캠만** 쓴다(접근 단계 한정).

#### 2.3.3 1차 발달 — 빈 컨베이어 옹알이 (재구심 `M_self`)

- **데이터**(`bvc_dataset_gen.py --stage babble`): 컵·뚜껑·액체·팝콘통 바디를 장면 밖 `(1.5, −1.5, 0.05)`로 치운다(기존 `Cam1TopCupDetector`의 배경 생성 방식과 같음). 관절 공간 Ornstein–Uhlenbeck 옹알이(θ = 1.5, σ = 관절 범위의 25 %)를 쓰되 벨트·통과의 충돌 영역은 `q_ready` 주변 안전 상자로 제한한다. **200 에피소드 × 150 프레임 × 3캠 = 약 9만 프레임**. 에피소드마다 조명을 고정 랜덤화하고, 평가용 seg GT 팔 마스크를 함께 저장한다(학습에는 쓰지 않음).
- **자기지도 타깃**(실기에서도 라벨 없이 재현 가능): 에피소드 배경 `B = median_t(E_t)`. 팔이 계속 움직이므로 중앙값은 빈 장면에 가깝다. 타깃 `Ŷ_self = open_3×3( ||E_t − B||₂ > τ_b )`이고 τ_b는 에피소드별 Otsu로 정한다.
- **손실**
  - `L_reaff = BCE(M_self, Ŷ_self) + λ_d·Dice(M_self, Ŷ_self) + λ_s·mean(M_self)·1[‖dq‖ < ε ∧ 장면 정지 구간 아님]`
  - 시간 일관성: `L_tc = ‖M_self(q_t) − warp_{Δq}(M_self(q_{t−1}))‖₁` (생략 가능, ablation 항목)
  - 계수: λ_d = 1.0, λ_s = 0.05. 이 단계에서는 Stage 1 트렁크와 헤드 ①만 학습하고, 헤드 ①이 **주로 proprio 경로로 결정되도록** 정제 항의 이미지 경로 가중을 0.3으로 묶는다. 그래야 컵이 나타나도 "전경 아무거나"를 자기로 착각하지 않는다.
- **수렴 판정**: 검증 IoU(seg GT 대비)의 5 epoch 이동평균 개선이 0.5 %p 미만이면 멈추고 헤드 ①을 동결한다.

#### 2.3.4 2차 발달 — 컵 주행 + 광학 증강 (외구심 → 배측·복측)

- **데이터**(`--stage cup`): 300 에피소드. 컵 변형 {CGV 빨강, 흰 종이, 크래프트, 투명 PET(α 0.18~0.35, specular 0.8, 뚜껑 유무)}를 쓰고, `cup_xy_offset ~ U([−0.03, 0.06] × [−0.03, 0.03])`로 둔다. 컨베이어 도착 40프레임(공통 운명)과 전문가 4스킬 실행, 옹알이를 섞는다. 20 %는 팝콘통 방해물을 넣고, 각 에피소드에 1차와 같은 조명 랜덤화를 적용한다.
- **외구심 교사 신호(분석적, 실기 재현 가능)**: `X_t = ReLU(‖E_t − B‖₂ − τ_b) · (1 − M_self)`. 연결 성분 중 **공통 운명**(벨트 구간에서 성분 중심의 프레임 간 이동이 벨트 속도의 호모그래피 투영과 일치, 허용 ±1.5 px)과 면적 하한(32² 기준 ≥ 4 px)을 통과한 것을 Spelke 덩어리 `Ŷ_obj`로 둔다. 벨트가 멈춘 뒤에는 마지막 마스크를 시간 추적으로 유지한다.
- **손실**(T(3) 추정을 지배하는 배측 항에 가중을 둔다)
  - 객체성(학생 = 헤드 ②): `L_obj = BCE(M_obj, Ŷ_obj) + Dice(M_obj, Ŷ_obj)`
  - 배측 중심점(키포인트 0): `L_cent = ‖E_soft[u,v]_0 − centroid(Ŷ_obj)‖₂²`, 존재 `L_pres = BCE(pres_0, area(Ŷ_obj) > a_min)`
  - 배측 등변성(기하 증강, 변환 기지): 무작위 평행이동·크롭 `A`에 대해 `L_eq = ‖kp(A·I) − A·kp(I)‖₂²` (K = 8 전체), 벨트 이동 프레임쌍에서 `‖kp_0(I_{t+1}) − kp_0(I_t) − Δu_belt‖₂²`
  - 배측 광학 불변성: 광학 증강 `P`에 대해 `L_inv,d = ‖kp(P·I) − kp(I)‖₂²`
  - 키포인트 분산(붕괴 방지, k = 1..7): `L_spread = Σ_{k≠k'} exp(−‖kp_k − kp_k'‖² / 0.05)`
  - 복측 VICReg + EMA 표적: 두 광학 뷰 `P_a·I`, `P_b·I`(같은 기하). 온라인 `z_a = proj(v(P_a I))`, 표적 `z_b = proj_ema(v_ema(P_b I))`(stop-grad, 모멘텀 0.996 → 0.999 코사인 스케줄).
    `L_vic = 25·MSE(z_a, z_b) + 25·[Var(z_a)] + 1·[Cov(z_a)]`, 여기서 `Var(z) = mean_j ReLU(1 − sqrt(Var(z_j) + 1e-4))`, `Cov(z) = (1/d)·Σ_{i≠j} C(z)_ij²`
  - **총합**: `L_2 = L_vic + 2.0·L_cent + 1.0·L_obj + 0.5·L_eq + 0.5·L_inv,d + 0.2·L_pres + 0.05·L_spread`. 헤드 ①은 동결하고, 트렁크는 1차 가중치에서 시작하며 학습률 0.3배.
- **광학 증강 `P`**(뷰 단위): 밝기 ×[0.35, 1.5], 감마 [0.7, 1.4], **색온도** 2700~6500 K(흑체 RGB 게인 표), 무작위 다각형 **그림자** 곱 [0.4, 0.8](가우시안 경계), 블러 σ ≤ 1.0, 센서 노이즈 σ ≤ 6, JPEG 품질 50~95(실기 USB 캠 압축 대비). 장면 단위 조명 랜덤화(MjModel 광원 diffuse ×[0.35, 1.4], 위치 ±0.15 m, castshadow 토글, headlight ambient)와 함께 쓴다.
- **최적화**: AdamW lr 1e-3(1차) / 3e-4(2차), wd 1e-4, 배치 128, 1차 20 epoch, 2차 40 epoch. 로컬 XPU(`torch 2.15+xpu`) 또는 `edu10` A6000. 모델이 약 0.3 M 파라미터라 어느 쪽이든 1시간 이내로 예상한다(추정).

### 2.4 Stage 2 — 수초화(동결)와 인터페이스 호환

- **동결**: 2차 수렴 판정(G2 지표 3 epoch 정체) 후 `requires_grad_(False)`, BN 폴딩, 학습 전용 프로젝터·EMA 제거. 체크포인트 SHA-256을 기록한다.
- **`z_map` 인터페이스 `(B,256,8,8)` 구성**(카메라별):
  `G = cat[ l2c(avgpool2(P16)) (96), l2c(avgpool2(V16)) (96), 1.5·l2c(avgpool4(H_dorsal)) (8), avgpool4(M_obj) (1), avgpool4(M_self) (1), 0.5·l2c(avgpool8(S_t)) (20), 0.5·l2c(avgpool8(edge_skip)) (4) ]` = 226 ch @8². 여기서 `l2c`는 채널군 L2 정규화, `V16`은 복측 1×1 사전풀 맵이다.
  `z_map = ReLU(W_fix ⊛ G)`. `W_fix ∈ R^{256×226}`은 **시드 고정 블록 직교 1×1**(학습 파라미터 0개, `build_block_qr_orf_matrix`와 같은 철학)이다. ReLU 덕분에 `spatial_softmax` 모드의 GAP ≥ 0 조건도 만족한다.
- **크기·연산 예산**: Stage 1 약 0.26 M 파라미터(재구심 디코더 3개 약 0.14 M, 복측 MLP 약 0.08 M, 트렁크와 기타 약 0.04 M), 고정 1×1 약 0.06 M. fp32 기준 **약 1.3~2 MB → 목표 2~5 MB 이내**. 연산량은 약 45 MMAC/이미지, 듀얼캠 약 0.09 GMAC로 ResNet L1-L3 듀얼캠(약 0.91 GMAC) 대비 **약 1/10**이다.
- **BVC ONNX 입출력 계약** (`dtra_cinema_bvc_opset17.onnx`, 정적 배치 1)

  | 방향 | 이름 | shape |
  |---|---|---|
  | in | `agentview_f32`, `eye_in_hand_f32` | `(1,3,128,128)` 0~255 |
  | in | `proprio` | `(1,12)` |
  | in | `dq6` | `(1,6)` (런타임이 직전 proprio와의 차분으로 계산) |
  | in/out | `trace_av_in/out`, `trace_eih_in/out` | `(1,20,64,64)` |
  | out | `fa`, `fe` | `(1,256,8,8)` |
  | out | `dorsal_uv_av`, `dorsal_conf_av` | `(1,8,2)`, `(1,8)` |
  | out | `obj_mask_av`, `self_mask_av` | `(1,1,32,32)` (디버그·OOD용, 선택) |
  | out | `ventral_av`, `ventral_eih` | `(1,128)` (cam3 라우터 겸용) |

- **ORF 헤드 위치 — NumPy 권장**: `FrozenORFTrunk.forward_orf`(이미 NumPy)와 `key_vis`/`cmc_vis` 투영(`w_key_vis`, `w_rerank`를 새 npz에 저장)을 `EdgeBVCOrganRuntime.extract_perception_onnx` 안에서 실행한다. T(3) 정규화된 proprio `p̃`를 ORF에 넣어야 해서, 순서상 BVC → T(3) → ORF로 **두 단계로 나누는 것이 자연스럽다.** 기존 그래프(`_StaticDualCamORFPerceptionONNX`)는 ORF를 이미지와 같은 그래프에 묶어 이 순서를 만들 수 없다.
- **ResNet-18 폴백 (설정 한 줄)**: `vision/config.yaml`에 추가할 키는 다음과 같다.
  ```yaml
  perception:
    trunk: "bvc"            # "bvc" | "resnet18"  ← 이 한 줄로 전환
    packages:
      bvc:      {onnx: "vision/models/dtra_cinema_bvc_opset17.onnx",       pool: "vision/weights/dtra_cinema_bvc_pool.npz",      router_bank: "vision/weights/dtra_bvc_router_bank.npz"}
      resnet18: {onnx: "vision/models/dtra_cinema_orf_trunk_opset17.onnx", pool: "vision/weights/dtra_cinema_analytic_pool.npz", router_bank: "vision/weights/dtra_bank.npz"}
    t3_adapter: {enabled: true, homography: "vision/weights/cam1_lid_plane_homography.npz"}
  ```
  팩토리 `load_edge_runtime(cfg)`는 `trunk`에 따라 `EdgeBVCOrganRuntime.from_bvc_package` 또는 기존 `EdgeStaticOrganRuntime.from_package`를 고른다. **셀 풀이 트렁크 특징에 종속되므로 `(onnx, pool, router_bank)` 3종을 쌍으로 묶어 바꾼다.** T(3) 어댑터는 두 트렁크 모두에서 켤 수 있다. resnet18 모드에서는 중심점을 기존 `Cam1TopCupDetector`가 대신 공급한다.
- **cam3 OOD 라우터**: `DTRAVisionRouter(d_feat=128, ...)`에 `ventral` 128차원을 넣는 얇은 어댑터 `BVCVisionRouterBackend`를 `vision/` 안에 새로 만든다. 등록은 새 뱅크 파일에 한다. `U_geom` 임계 0.32는 BVC 공간에서 다시 보정한다(G2 팝콘통 항목).

### 2.5 Phase-Gated T(3) 어댑터

**왜 T(3)이고 SE(3)가 아닌가**: 컵은 축대칭 원통이라 yaw를 관측할 수 없고 의미도 없다. 컨베이어가 컵을 벨트 평면 위에서 평행이동시킬 뿐 기울이지 않으므로 롤·피치는 0이다. 그래서 참조 구현 `weighted_kabsch_se3` / `estimate_se3_kabsch_ransac`의 **translation-only 분기**(`R = I`, `t = Σ w (dst − src)`)만 NumPy로 옮긴다. `pose_world_to_object_knots` / `transport_object_knots_to_world`도 `R = I`로 특수화하면 `p_obj = p_world − t`, `p_world = p_obj + t`이다.

#### 2.5.1 평행이동 추정 `t̂`

1. 호모그래피: `cam1_top` 픽셀 `(u,v)`(128² 기준, `dorsal_uv_av[0]`를 픽셀로 변환)를 **뚜껑 평면 z_h = belt_z + cup_h + 0.003 ≈ 0.243 m**의 월드 `(x,y)`로 보내는 3×3 DLT(`cv2.findHomography`, 9점 이상)를 쓴다. 시뮬에서는 GT 컵 위치 3×3 격자로, 실기에서는 같은 높이에 둔 인쇄 ArUco 보드로 보정한다. 기존 3×2 아핀보다 원근 왜곡에 강하다(G5에서 비교).
2. 키포인트 합의: 등록 시 프로토타입 키포인트 `src_k`(평면 투영)와 현재 `dst_k`의 conf 가중 translation-only RANSAC(인라이어 4 mm, 32회)를 한다. 인라이어가 2개 미만이면 키포인트 0만 쓴다.
3. `t̂ = (x̂ − x_nom, ŷ − y_nom, 0)`, `c_nom = pickup_cup_xy = (0.045, 0.340)`. z 성분은 0으로 고정한다(벨트 높이 고정). 추후 손목 캠 깊이 추정을 붙일 수 있게 자리만 남긴다.
4. 시간 필터: EMA β = 0.6과 게이트 거절(틱 사이 점프 > 15 mm이면서 conf < 0.5면 무시), 안전 클램프 `‖t̂‖ ≤ 0.06 m`(IK 도달 범위로 검증한 값). 초과하면 `U_geom`을 올려 RLS 쓰기를 막고 정지·재시도를 요청한다.

#### 2.5.2 게이트 `g`

| 조건 | g | 좌표계 |
|---|---|---|
| 선택 셀의 frame 태그가 `object_t3`(Cinema: 셀 0 = `pick_cup_from_conveyor`) **그리고** 파지 전(그리퍼 개방) | 1, `t̂` 매 틱 갱신 | 객체(컵) 좌표 |
| 셀 0 안에서 파지 순간(히스테리시스 상태가 닫힘으로 전환, 또는 `q[5] ≤ hold + 0.1 rad`) | 1, **`t̂` 래치(고정)** | 객체 좌표 유지(리프트 웨이포인트도 컵 상대 xy와 절대 z라서 일관됨) |
| frame 태그 `world`(셀 1 `hook_strip_and_glide_through` = LidCatch/ㄴ| 분리, 셀 2 `pour` = 배수, 셀 3 `toss` = 투하·복귀) | 0 | 월드 고정 |
| `dorsal_conf_av[0] < 0.35`이거나 호모그래피 역투영 잔차 > 6 mm | 0, `U_geom ≥ u_adapt_max + 0.06` | 월드(안전 폴백), RLS 쓰기 차단 |

- **태그 저장**: 새 풀 npz 메타에 `cell_frame: {"0": "object_t3", "1": "world", "2": "world", "3": "world"}`를 둔다. 나중에 `auto_segment_demo`로 서브셀이 생기면 규칙 기반으로 자동 태깅한다: `parent_task == pick` 이고 `entry_gripper_closed == False`면 `object_t3`, 그 밖은 `world`.
- **순환 의존 해소**: 게이트는 라우팅 **전에** 필요하다. 그래서 (i) 직전 틱의 `prev_selected` 태그를 쓰고, (ii) 에피소드 첫 틱은 언어 프롬프트가 속한 스킬의 태그를 쓴다(Cinema 루프는 스킬별 프롬프트를 주므로 결정적이다).
- **셀 등록**: 셀 0의 데모는 GT 오프셋으로 정규화한 `p̃`(claw_xyz − t_gt)로 등록하고, 셀 1~3은 기존처럼 월드 proprio로 등록한다. 그러면 셀 0의 `base_cp`(proprio에 선형)와 `V_r`/`A_r`이 정규 좌표에서 학습된다.

#### 2.5.3 관절공간 이송 (정확한 T(3) 군작용)

정책 출력 `traj ∈ (16, 6)`(정규화 관절) → `Q = traj · ACTION_SCALE_SO101`. 앞 4축(`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex`)에 대해 다음을 계산한다.

```
p_k      = FK_claw(Q_k)                         # (16,3) 배치 NumPy FK (cupclaw_center_site)
p*_k     = p_k + g·t̂                            # 정준 → 월드 평행이동
repeat 3:  J_k = ∂FK/∂q[:4] (16,3,4) 해석적
           Δq_k = J_kᵀ (J_k J_kᵀ + λ²I)⁻¹ (p*_k − FK(Q_k)),  λ = 0.02
           Q_k[:4] += Δq_k ;  clip to joint range
Q_k[4:6] 불변 (wrist_roll, gripper) ;  traj' = Q / ACTION_SCALE_SO101
```

- 잔차 `‖p*_k − FK(Q_k)‖ ≤ 1 mm`(G5)를 확인하고, 실패한 점은 g = 0으로 되돌린다. 손목 자세(컵 수직)는 `solve_ik_claw`의 `prefer_upright_cup` 항과 같은 2차 목적(그리퍼 y축 ↔ 월드 z 정렬)을 null-space에 넣어 유지한다.
- **FK 출처**: `build_cinema_mujoco_xml`의 바디 체인(`base` quat yaw 150° → shoulder → upper_arm → lower_arm → wrist → gripper → `cupclaw_center_site (0.036, 0, −0.100)`)을 그대로 옮긴 동차변환 곱이다. MuJoCo `site_xpos`와 무작위 1만 자세에서 최대 오차 < 0.1 mm(G5-0)를 확인한다.
- **비용**: 16점 × 3반복 배치 연산으로 x86 약 0.2 ms 이하(목표), Pi 5 ≤ 1 ms(목표, 미측정).
- **기존 경로와의 관계**: `_build_camera_pickup_traj_edge` + Mode B RLS로 오프셋을 메우던 경로를 기하적으로 정확한 이송으로 바꾼다. RLS 쓰기는 마찰·서보 지연 같은 **동역학 잔차** 전용으로 남긴다. 이렇게 하면 오프셋 때문에 생기던 쓰기가 사라져 Gate 2/3 게이팅의 해석이 깨끗해진다.

### 2.6 패키지 크기 예산

| 구성 | `multiscale_grid` 유지 | `spatial_softmax` 전환 (권장 A/B) |
|---|---:|---:|
| BVC ONNX (Stage 0+1+인터페이스, fp32) | 약 1.3~2 MB | 약 1.3~2 MB |
| ORF 헤드 행렬 (`w_vis_orf`, `w_jnt_orf`) | 약 21.0 MB | 약 3.2 MB |
| Key·CMC 투영 (`w_key_vis`, `w_rerank`) | 약 7.2 MB | 약 7.2 MB |
| 셀 풀 (`k_max = 32`) | 약 5.07 MB | 약 5.07 MB |
| **합계 (fp32)** | **약 35 MB** | **약 17~18 MB** |
| 헤드를 fp16으로 저장하고 로드 시 fp32로 변환 | 약 21 MB | 약 12 MB |

- "ONNX 2~5 MB" 목표는 **BVC 그래프 단독**으로 달성한다. 전체 패키지는 ORF 헤드 차원(`pool_mode`)이 좌우한다. `spatial_softmax`는 배측 Spatial Softmax와 구조가 같아 BVC와 의미적으로도 맞지만, 셀 풀을 다시 등록해야 한다(Cinema는 4셀이라 수 분이면 됨). 둘 다 시뮬 G4로 비교해 고른다.

### 2.7 CPU 지연 예산 (단위 ms, 1 제어 틱, 듀얼캠)

| 단계 | x86 프록시 기준 / 목표 (이 노트북, `intra_op = 4`) | **Pi 5 목표 (미측정)** |
|---|---|---|
| 캡처 + 리사이즈 640×480→128² ×2 | 시뮬 해당 없음 | ≤ 3 |
| ResNet 인지 그래프 (참고 기준선) | 실측 p50 5.55 ~ **13.15** (분산 큼) | 실측 필요 (수십 ms 예상) |
| BVC ONNX ×2캠 | 목표 p50 ≤ 2.0 | ≤ 8 |
| NumPy ORF·Key·CMC 헤드 | 목표 ≤ 1.0 (`multiscale`) / ≤ 0.5 (`spatial_softmax`) | ≤ 4 / ≤ 2 |
| T(3) 추정 + 관절공간 이송 | 목표 ≤ 0.3 | ≤ 1 |
| 동적 코어 `step_from_perception` | 실측 p50 0.156 (Step 3) | ≤ 1 |
| RLS 쓰기 (게이트 통과 시만) | 실측 p50 0.715 (Step 3) | ≤ 3 |
| **틱 합계** | **목표 p50 ≤ 4, p95 ≤ 6** | **목표 p50 ≤ 20, p95 ≤ 30** (≥ 30 Hz 카메라 틱) |

---

## 3. 시뮬레이션 검증 성공 기준 (게이트)

공통 규칙: 시드 {42, 100, 2026}, 평가 에피소드 **n ≥ 20/조건**, SR은 **Wilson 95 % CI**를 함께 보고한다. 기준선은 기존 ResNet 패키지(`perception.trunk: resnet18`)를 **같은 시드와 같은 오프셋**으로 다시 측정한 값이다(Step 3의 n = 4 수치는 인용만 하고 비교 기준으로 쓰지 않음). GT 마스크는 seg 렌더링으로 만들고 **평가에만** 쓴다. 결과는 `vision/sim/outputs/bvc_t3_gates_seed{N}.json`에 저장한다.

| 게이트 | 지표 | 통과 기준 |
|---|---|---|
| **G0 Stage 0 무결성** | 학습 파라미터 수 / ONNX 패리티 / 조명 배율 불변 | `0개` / PyTorch↔ORT 최대 오차 < 1e-5 / `cos(E(I), E(0.5·I)) ≥ 0.98` (분할정규화 채널) |
| **G1 재구심** | `M_self` IoU vs GT 팔 마스크 (빈 벨트 홀드아웃) | `cam1_top` ≥ 0.70, `cam2_wrist` ≥ 0.80, `cam3` ≥ 0.75. 컵을 넣었을 때 **컵 픽셀의 자기 오분류 ≤ 5 %** |
| **G2 외구심 분리** | `M_obj` IoU vs GT(컵 ∪ 뚜껑 ∪ 빨대), 호모그래피 후 월드 중심점 오차, 검출 재현율 | **종이컵**(빨강·흰·크래프트): IoU `cam1` ≥ 0.60, `cam3` ≥ 0.70 / 중심점 p50 ≤ 4 mm, p90 ≤ 8 mm / 재현율 ≥ 98 %<br>**투명 PET**: IoU `cam1` ≥ 0.45, `cam3` ≥ 0.55 / p50 ≤ 6 mm, p90 ≤ 12 mm / 재현율 ≥ 95 %<br>팝콘통 OOD: `OTHER_TRASH` 거절 **100 %**, 오기입 0건<br>비교: 같은 조건의 기존 `Cam1TopCupDetector` 오차를 병기 |
| **G3 조명 강건성** | 밝기 ×{0.35, 0.6, 1.0, 1.4} × 색온도 {2700, 4000, 6500 K} × 그림자 on/off | 중심점 p90 악화 ≤ +3 mm (공칭 대비) / 복측 `cos(v_clean, v_perturbed)` ≥ 0.90 / RouteAcc 100 % |
| **G4 정책 SR** | 4스킬 full pipeline SR(`EpisodeMetrics.full_pipeline_success`), 픽업 SR, **조명 교란 SR 유지율** = SR_교란 / SR_공칭 | 공칭 full SR ≥ ResNet 기준선(CI 겹침 허용, 점추정 하락 ≤ 5 %p) / 픽업 SR ≥ 95 % (보지 못한 오프셋 ±0.03~0.06 m) / **유지율 ≥ 0.85** (RLS 없이; ResNet 동결 기준선은 Step 3에서 0 %) / Mode B RLS를 켰을 때 쓰기 중 오프셋 원인 쓰기 0건 |
| **G5 T(3) 어댑터** | FK 패리티 / 파지 시점 claw–컵 xy 오차 / IK 잔차 / 관절 한계 위반 / 월드 단계 비간섭 | FK 최대 오차 < 0.1 mm / 오프셋 격자 ±{0.03, 0.06} m에서 xy 오차 p90 ≤ 5 mm / IK 잔차 ≤ 1 mm / 위반 0건 / `lid_pried_by_hook`·`liquid_poured_ratio`가 어댑터 off 대비 하락 없음 / **ablation**: 어댑터 off, 3×2 아핀 vs 3×3 DLT, 래치 off |
| **G6 패키지** | BVC ONNX 크기 / 전체 패키지 / 런타임 torch import / 정책 autograd | **≤ 5 MB** (목표 2~5) / `spatial_softmax` ≤ 18 MB 또는 `multiscale` ≤ 35 MB (fp32) / 0 / `autograd_grad_updates = 0` / ORT↔PyTorch `z_map` 오차 < 1e-5 / 스냅백 후 trace·δz 0.0000 |
| **G7 지연** | 아래 프로토콜로 p50/p95 | **x86 프록시**: BVC 듀얼캠 p50 ≤ 2.0 ms, 틱 합계 p50 ≤ 4 ms, p95 ≤ 6 ms(1스레드 수치도 병기)<br>**Pi 5 실기기**: 틱 합계 p50 ≤ 20 ms, p95 ≤ 30 ms. 같은 프로토콜로 ResNet 그래프도 측정해 대조. **실측 전까지 '미측정'으로 표기** |

**지연 측정 프로토콜 (G7, 두 플랫폼 공통)**: 단독 프로세스, `OMP/OPENBLAS/MKL_NUM_THREADS = 4`, ORT `intra_op = 4`, `inter_op = 1`, warmup 16 / iters 200, p50·p95·평균을 기록한다. 플랫폼 정보도 JSON에 남긴다. x86은 Windows 전원 모드와 AC/배터리 여부, Pi 5는 `vcgencmd measure_temp`, `vcgencmd get_throttled`, CPU governor(`performance`), 쿨러 유무다. x86 수치는 키 이름에 `x86_proxy_`, Pi 수치는 `pi5_ondevice_` 접두사를 붙여 **섞이지 않게** 한다.
→ 통합 테스트 `total_step_ms < 10 ms`처럼 단일 스텝에 단언하는 방식은 분산 때문에 깨지기 쉽다. 새 테스트(`vision/tests/test_bvc_t3_edge.py`)는 50회 이상의 p50에 프록시 임계를 적용한다. 기존 테스트 파일은 수정하지 않는다.

---

## 4. 일정 (오늘 11/30 월 → 실기 진입 12/4 금 ~ 12/8 화, M2 마감 12/8에 맞춤)

| 날짜 | 작업 | 산출 / 게이트 |
|---|---|---|
| 12/1 (화) | Stage 0, SO-101 NumPy FK, 도메인 랜덤화, 1차 옹알이 데이터 생성 | G0, G5-FK 패리티 |
| 12/2 (수) | Stage 1 1차 학습(재구심), 2차 컵 주행 데이터 생성 | G1 |
| 12/3 (목) | Stage 1 2차 학습(외구심·배측·복측), T(3) 어댑터, 셀 0 정규 좌표 재등록 | G2, G3, G5 |
| 12/4 (금) | Stage 2 동결·내보내기, `EdgeBVCOrganRuntime`, 시뮬 n ≥ 20 SR, `pool_mode` A/B | G4, G6, G7(x86) → **실기 진입 판정** |
| 12/5~6 | 여유 버퍼(G 미달 항목 보정) | — |
| 12/7 (월)~12/8 (화) | Pi 5 ORT 설치·지연 실측, 실제 카메라 호모그래피(ArUco), 빈 벨트 **실기 옹알이로 Stage 1 자기지도 미세조정**(라벨 없음), SO-101 단일 픽업 | G7(Pi 5), 실기 픽업 |

**실기 진입 조건**: G0~G6 전부 통과와 G7 x86 프록시 통과. 하나라도 실패하면 그 항목만 `perception.trunk: resnet18` 폴백으로 시뮬 비교만 하고 실기에는 올리지 않는다(원칙 유지).

---

## 5. 실기 이전 체크리스트 (Pi 5 / SO-101)

- `vision/config.yaml`의 TODO(카메라 인덱스, 해상도, 노출)를 실측하고 노출은 **수동 고정**한다(Stage 0 trace와 배경 모델이 자동 노출에 흔들림).
- 카메라 3대(CAM1 상단, CAM2 손목, CAM3 작업영역)가 시뮬 카메라와 대응하는지 확인한다. 실기 화각·위치가 다르면 Stage 1을 실기 옹알이로 미세조정하고 호모그래피를 다시 보정한다.
- SO-101 관절 영점과 방향 부호(`so101-lab/soarm/robot.py`)가 시뮬 관절 규약과 맞는지 확인한다. **실기 팔 구동은 `arm/` 담당과 합의**하고(팀 합의 필요), 옹알이는 안전 상자와 저속(STS3215 토크 제한) 안에서만 한다.
- `onnxruntime` ARM64 휠(opset 17 지원 버전)과 NumPy BLAS(OpenBLAS) 스레드 설정을 확인한다.

---

## 6. 사용자 결정이 필요한 사항 (→ 11/30 확정, 7절 참조)

1. **`pool_mode`**: `multiscale_grid` 유지(패키지 약 35 MB) vs `spatial_softmax` 전환(약 17 MB, 배측 구조와 일치, 셀 풀 재등록). → 권장: 시뮬 G4 A/B 후 결정, 기본 후보는 `spatial_softmax`.
2. **ORF 헤드 위치**: NumPy(권장, T(3) 정규화 순서 때문) vs 별도 소형 ONNX.
3. **학습 장소**: 로컬 XPU vs `edu10` A6000(데이터 생성은 로컬 MuJoCo, 학습만 원격으로 해도 됨).
4. **실기 옹알이 데이터 수집**: 12/7에 빈 벨트에서 실제 팔을 구동해야 한다. `arm/` 담당과의 합의 일정이 필요하다.

---

## 7. 확정 결정 및 설계 보완 (11/30 사용자 검토 반영)

### 7.1 결정 사항

1. **`pool_mode` = `multiscale_grid` 기본.** 2.6절 표의 `spatial_softmax` 열은 **보류 옵션**이다. Stage 2 고정 직교 투영+ReLU가 좌표 의미를 섞어 spatial softmax의 `E[x], E[y]`가 붕괴할 위험이 있기 때문이다. 기본안이 G0~G6을 통과한 **뒤** Pi 5 틱 p50이 20 ms를 넘을 때만 A/B로 연다. G6 패키지 기준은 `multiscale` ≤ 35 MB(fp32)를 적용한다.
2. **실행 위치**: Stage 0, SO-101 FK, 도메인 랜덤화, 데이터 생성, ONNX 패리티·지연 검증은 **로컬**(Windows, MuJoCo 3.3.0, ORT 1.32.0)에서 한다. Stage 1(FiLM 재구심, VICReg/EMA) 학습은 **`edu10`**(A6000, `venv_libero`)에서 한다. 데이터 샤드는 `run_scp_a6000.py`의 8 MB 청크 패턴으로 보내고, 학습된 `bvc_stage1.pt`는 로컬로 회수해 내보내기와 ORT 검증을 로컬에서 한다.
3. **실기 옹알이 = 12/7**(안전 조인트 리밋과 저속 구동 기준은 `arm/` 담당과 11/30 합의 예정). **플랜 B**: 실기 구동이 불가능하면 팔을 `q_ready`에 고정한 채 실기 빈 벨트 배경 프레임(조명 변화 포함, 1분 이상)만 수집한다. 이것으로 배경 모델과 Stage 0 분할정규화 상수를 재보정하고, `M_self`는 시뮬 바디스키마 디코더에 실기 호모그래피·카메라 외부 파라미터 정합만 적용해 쓴다.

### 7.2 보완 1 — MVP 컷라인과 폴백 분기점

| 시점 | 검증 대상 (독립) | 통과 시 | 미달 시 |
|---|---|---|---|
| **12/2 (수) 종료** | `Stage 0 + T(3) 어댑터(3×3 DLT + 배치 DLS-IK)`의 **기하 이송만** 검증. 중심점은 Stage 0 외구심 교사 마스크(`‖E_t − B‖`·연결성분, 학습 없음)로 공급. G0, G5(FK 패리티, 파지 xy p90 ≤ 5 mm, IK 잔차 ≤ 1 mm) | Stage 1 진행 | T(3)를 끄고 기존 `_build_camera_pickup_traj_edge` 경로 유지, 원인 분석 |
| **12/3 (목) 종료 = 분기점 D** | Stage 1 VICReg/외구심 학습 결과의 G2 IoU(종이 ≥ 0.60, 투명 ≥ 0.45 @cam1) | BVC 전체 경로로 12/4 패키지화 | **M2(12/8)용 즉시 폴백**: ① `perception.trunk: resnet18` + T(3) 어댑터(중심점은 Stage 0 마스크), 또는 ② Stage 0 마스크 중심점 + T(3) 어댑터 + ResNet 정책 그래프. 실기에는 ①을 우선 쓰고 BVC는 M3로 이월 |

- 분기점 D의 판정은 `vision/sim/eval_bvc_t3_gates.py --gate G2`가 낸 JSON 한 파일로 결정한다(사람 재량 없음).
- 이 분기는 "실기에 ResNet 미투입" 원칙의 **명시적 예외**다. M2 시연 안정성이 원칙보다 우선할 때만 쓴다.

### 7.3 보완 2 — 모션 래그 (leaky trace가 `t̂`를 끌지 않도록)

- **문제**: 고정 α = 0.6이면 trace의 정상상태 지연이 `α/(1−α) = 1.5`프레임이다. 벨트 0.095 m/s, 15 Hz 기준 프레임당 6.3 mm이므로 **이동 중 중심점이 약 9.5 mm 뒤처진다**(이론값, 7.5절에 시뮬 실측).
- **대책 (둘 다 적용)**
  1. **화소별 운동 게이트 α 감쇠**: `α_t(x) = α0 · s_t · (1 − clip(Tbar_t(x)/τ_m, 0, 1))`. `Tbar_t`는 과도 채널 평균 `|E_t − S_{t−1}|`이고 τ_m = 0.15다. 움직이는 화소는 trace가 즉시 현재값으로 리셋되어 지연이 0이 되고, 정지 화소는 시간 평활(노이즈 억제)을 그대로 받는다. `s_t`는 에피소드 첫 프레임에 0을 넣는 콜드스타트 스칼라 입력(`alpha_scale`)이다.
  2. **정지 구간 판정 후 `t̂` 확정**: 외구심 마스크 안의 과도 에너지 평균이 τ_stop 미만인 프레임이 **연속 3프레임** 이어지고 중심점 변화가 3프레임 동안 2 mm 미만일 때만 `t̂`를 갱신·래치한다. 이동 중의 `t̂`는 진단용으로만 기록하고 정책에 넣지 않는다. 픽업은 벨트 정지 뒤에만 시작하므로 SR 손실은 없다.
- 배측 헤드 입력에는 trace `S_t`와 함께 **순시 `E_t` 투명 에지 스킵**(2.3.2)이 들어가므로, 이중으로 안전하다.

### 7.4 보완 3 — x86 프록시 지연 측정 고정 조건

오늘 측정 기기 상태: **Intel Core Ultra 5 325 (하이브리드 P/E 8코어 8스레드), 전원 구성표 "균형 조정"(GUID `381b4222-…`), 배터리 방전 중(67 %)**. 1.2절의 13.15 ms 측정은 이 상태에서 나왔다. 하이브리드 코어 + 배터리 + 균형 모드는 Step 3 기록(5.55 ms)과 2.4배 차이 나는 원인으로 가장 유력하다.

| 항목 | 고정값 |
|---|---|
| 전원 | **AC 연결 필수**, 전원 구성표 **고성능**(`powercfg /setactive SCHEME_MIN`), 측정 후 원복. JSON에 `powercfg /getactivescheme` 출력과 `Win32_Battery.BatteryStatus`(2 = AC) 기록 |
| 스레드 | `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 4`, ORT `intra_op = 4`, `inter_op = 1`, `ORT_ENABLE_ALL`. 1스레드 수치를 병기 |
| 코어 고정 | 프로세스를 P코어에 고정(`psutil.Process().cpu_affinity(P코어 목록)`; P/E 구분은 `GetSystemCpuSetInformation`의 EfficiencyClass로 판정해 JSON 기록). 우선순위 High |
| 워밍업·반복 | 단독 프로세스, 워밍업 **16회 버림** → 측정 **200회** → p50/p95/평균. 측정 전 30초 유휴, 다른 무거운 프로세스(브라우저 렌더, MuJoCo 뷰어) 종료 |
| 기록 키 | `x86_proxy_*` 접두사 + 위 메타데이터. Pi 5는 `pi5_ondevice_*` + `vcgencmd measure_temp`, `get_throttled`, governor `performance` |
| 판정 | 위 조건을 지키지 않은 측정은 게이트 판정에 쓰지 않는다(참고값으로만) |

### 7.5 12/1 일정 진행 결과 (11/30 착수분)

**새로 만든 파일**(기존 파일 무수정, 커밋 없음)
- `drawing-vla/dtra/core/baby_visual_cortex.py`: `RetinaStage0`과 `export_stage0_onnx`(Recycling `vision/third_party/dtra/`에 동일 복사). `drawing-vla/tests/test_baby_visual_cortex.py`(5개 테스트, third_party에도 복사).
- `Recycling_RobotArm/vision/so101_kinematics_np.py`(배치 FK, Jacobian, DLS reach), `vision/tests/test_so101_kinematics_np.py`(2개 테스트).
- `vision/sim/bvc_domain_rand.py`, `vision/sim/bvc_dataset_gen.py`(1차 옹알이), `vision/sim/eval_bvc_motion_lag.py`.

**G0 — Stage 0** (시뮬 3캠 × 3오프셋 = 9프레임으로 분할정규화 상수 σ_g = (0.165, 1.56, 0.028, 0.067) 보정)

| 항목 | 결과 | 판정 |
|---|---|---|
| 학습 파라미터 | 0개 (`parameters()` 비어 있음) | 통과 |
| 조명 배율 불변 cos(E(I), E(kI)) 최소 | k = 0.35: 0.990 / **0.5: 0.996** / 1.4: 0.982 (포화 포함) | 통과 (≥ 0.98) |
| ONNX opset 17 (듀얼캠 배치 2, trace 입출력) | 39.3 KB, 입력 `agentview_f32, eye_in_hand_f32 (1,3,128,128)`, `trace_*_in (1,20,64,64)`, `alpha_scale (1,1,1,1)` → `stage1_in_* (1,24,64,64)`, `trace_*_out` | — |
| ORT↔PyTorch 패리티 | 시뮬 프레임 최대 절대오차 4.0e-5, 합성 고대비 영상 3.8e-4 (출력 범위 7.15 대비 5e-5) | **기준 변경**: 절대 1e-5 대신 "출력 동적 범위 대비 1e-4"(float32 conv 순서 차이) |
| 지연 (참고값, 7.4 조건 미충족: 배터리 + 균형 모드) | 듀얼캠 4스레드 p50 **3.53 ms** / p95 4.75, 1스레드 p50 6.99 ms | ⚠️ BVC 전체 예산 2.0 ms를 Stage 0 단독으로 초과 |

- 최적화 경과: 커널 뱅크 융합과 카메라 배치화로 conv 노드를 30개에서 8개로 줄여 7.49 ms → 3.53 ms(4스레드)가 됐다. 남은 병목은 입력 1채널 stride-2 conv 두 개(Y128 뱅크, 시간의 약 40 %)다. **12/2 후속 작업**: space-to-depth(Y128 → 4ch@64)로 바꿔 Cin 1 stride-2 conv를 없앤 뒤, AC + 고성능 모드(7.4)에서 다시 측정한다. 박스 필터를 AveragePool로 바꾸는 안은 속도 이득 없이 ORT 패리티만 2.5e-2로 나빠져 기각했다.

**G5-FK — SO-101 NumPy 운동학**(MuJoCo 무의존)

| 항목 | 결과 | 기준 |
|---|---|---|
| FK vs MuJoCo `site_xpos` (무작위 2,000 자세) | 최대 **0.00008 mm** | < 0.1 mm 통과 |
| 위치 Jacobian vs `mj_jacSite` | 최대 7.8e-8 | 통과 |
| DLS reach (q_ready에서 ±3~5 cm 평행이동, 4반복) | 잔차 < 1 mm, 관절 한계 준수, wrist_roll·gripper 불변 | 통과 |
| 배치 비용 | 2,000 자세 FK + Jacobian 12 ms (x86, 참고) | — |

**7.3 모션 래그 실측** (`vision/sim/outputs/bvc_motion_lag*.json`): `cam1_top`에서 벨트 0.095 m/s, 15 Hz(6.33 mm/프레임)로 이동한 뒤 정지. 외구심 교사 마스크의 가중 중심점을 비교했다. 정지 바이어스(호모그래피 보정에 흡수됨)는 빼고, 64 격자 기준 1 px = 11.45 mm로 환산했다.

| 입력 | 이동 중 오차 평균 | 정지 직후 첫 프레임 오차 | 정지 구간 평균 | 노이즈 σ = 4일 때 정지 구간 |
|---|---:|---:|---:|---:|
| 순시 E_t | 17.4 mm | 0.0 mm | 0.0 mm | 0.105 mm |
| 고정 α = 0.6 trace | 20.9 mm | **16.7 mm** | 4.1 mm | 4.4 mm |
| **운동 게이트 α 감쇠 trace** (τ_m = 0.15) | 17.4 mm | **0.0 mm** | 0.0 mm | **0.059 mm** |

- 결론 1: 고정 α는 정지 후에도 수 프레임 동안 중심점을 끌고 간다(첫 프레임 16.7 mm). **운동 게이트 감쇠는 이 지연을 0으로 없애면서**, 정지 화소에서는 노이즈 평활(0.105 → 0.059 mm)을 유지한다. 7.3의 대책 1을 기본값(`motion_gated_trace=True`)으로 확정한다.
- 결론 2: 순시 E_t를 써도 **이동 중**에는 오차가 17 mm다(모션 블러 없는 렌더에서도 원근과 뚜껑·컵 겹침 때문에 위치마다 바이어스가 달라짐). 따라서 이동 중의 `t̂`는 정책에 쓰지 않는다는 7.3 대책 2(정지 판정 후 래치)가 필요하다. 이 규칙(3프레임 연속 변화 < 2 mm)은 정지 후 **2프레임째(frame 18)에 오차 0.002 mm로 래치**했고(노이즈 σ = 4: 0.021 mm), **이동 중 오래치는 0건**이었다.

**1차 옹알이 데이터**(`vision/sim/outputs/bvc_data/babble/`, 3워커 백그라운드 생성 중): 에피소드당 150프레임 @15 Hz × 3캠, 약 5.5 MB(압축), 워커당 약 59초/에피소드. 처음 13개 에피소드의 GT 팔 픽셀 비율은 cam1 5.0 %, cam2 10.2 %, cam3 18.4 %이고, 안전 필터 거절은 4회다. 렌더 병목은 그림자와 반사가 켜진 128² RGB 렌더 1회 약 100 ms(배터리 iGPU)이며, 시각 충실도를 위해 설정은 바꾸지 않았다. 완료 후 manifest(SHA-256 포함)로 확정하고 edu10에 8 MB 청크로 전송한다.

**1차 옹알이 데이터 확정**: 200/200 에피소드(누락 0), 총 1.158 GB, 워커당 평균 41.3초/에피소드, 안전 필터 거절 95회. GT 팔 픽셀 비율 평균은 cam1 5.0 %, cam2 10.2 %, cam3 18.2 %이다. manifest SHA-256 `c38ad1771c278de601a635653b9dc64cf24da2b4e597dff0ee09b96532f2ac3e`(`vision/sim/outputs/bvc_data/babble/manifest.jsonl`, 에피소드별 SHA-256 포함). `vision/.gitignore`로 제외했다.

### 7.6 12/2 일정 결과 — 무마커 자기보정 + T(3) 기하 이송 독립 검증

**사용자 지시 반영**: 자로 잰 외부 파라미터나 호모그래피 대응점은 쓰지 않는다. 그리퍼 개폐 자기보정으로 P를 추정하고, 컵 높이에 대해서는 2-View 삼각측량을 우선하며 단일 뷰 광선-평면을 폴백으로 둔다. `cinema_sim_config.yaml`은 수정하지 않았다.

**새 파일**: `vision/handeye_calib.py`(`MarkerlessHandEyeCalibrator`, NumPy RANSAC/MSAC + Hartley DLT, 재투영 오차·SVD 조건수, JSON 저장·로드), `vision/sim/handeye_sim.py`(시뮬 `WiggleRig`, 검증 전용 MuJoCo GT P), `drawing-vla/dtra/core/t3_phase_gated_adapter.py`(`T3Estimator` 삼각측량→광선-평면 폴백, `StopLatch`, `PhaseGatedT3Adapter` 관절공간 DLS-IK 이송, 그리퍼 컵축 유지), `vision/sim/eval_t3_geometric_transport.py`. `so101_kinematics_np.py`에는 가동 조 FK(`moving_jaw_point`, MuJoCo 대비 0.00008 mm)와 `dls_reach(keep_axis=1)`를 추가했다. 테스트: `vision/tests/test_handeye_calib.py`(6개), `drawing-vla/tests/test_t3_phase_gated_adapter.py`(5개), 모두 통과. 보정 결과 파일은 `vision/sim/outputs/handeye/handeye_sim_seed42.json`(교체 가능).

**(1) 픽업 구역 카메라 커버리지 (seg 렌더 실측, 오프셋 ±3 cm × [−3, +6] cm)**
- 뚜껑 원판은 `cam1_top`과 `cam3_workzone`이 **동시에 본다**. 다만 cam3는 컵에서 약 18 cm 거리라 컵 본체가 세로 전체(v 0~127)를 채우고, 오프셋 x ≥ +0.03 m에서는 뚜껑도 좌측 경계에 닿는다. cam1은 픽업 구역이 화면 **위쪽 가장자리**에 있어, y = +0.03 m에서 빨대·뚜껑이 잘린다.
- 손목 캠은 움직이는 카메라라 개폐 보정(고정 카메라 전용) 대상이 아니다. 손목 캠 P(q)는 hand-eye AX = XB 문제라 M3로 이월한다.
- 따라서 이 시뮬 배치에서는 **`P_top` 광선-평면으로 12/4 게이트를 통과시키고**, 실기에서 cam3(또는 두 번째 고정 캠)를 픽업 구역이 화면 중앙에 오도록 배치하면 `T3Estimator`가 삼각측량으로 자동 전환된다. 전환 규칙은 "두 뷰 모두 유효(경계 잘림 ≤ 10 %)이고 보정 품질 게이트를 통과"이며, 합성 카메라로 높이 +15 mm까지 (X, Y, Z) 정확 복원을 테스트로 확인했다.
- **실기 권고**: 상단 캠의 광축 중심을 픽업 구역 o에 맞추고, cam3는 픽업 구역 전체가 화면 안에 들어오도록 30 cm 이상 떨어뜨린다.

**(2) 그리퍼 개폐 자기보정 (seed 42, 384² 렌더로 보정 후 128²로 축척, 35포즈)**

| 카메라 | 유효 관측 / 인라이어 | 재투영 오차 (384 px) | SVD 조건수 σ1/σ11 | GT P 대비 격자 오차 (128 px) | 판정 |
|---|---|---|---|---|---|
| `cam1_top` | 34 / 18 | 평균 1.87 px (128² 환산 0.62) | 6.18 | 평균 **2.95 px**, p90 4.25 | 사용 가능 (게이트 통과) |
| `cam3_workzone` | 14 / 14 | 평균 23.7 px | 6.25 | 발산 | **사용 불가**: 그리퍼가 화면을 크게 채워 차분 블롭이 대부분 경계에 잘림 |

- 개선 경과: 12포즈 단순 DLT(GT 대비 4 px, 대응점 편향을 과적합) → 블롭 정제(상대 임계 + 최대 연결 성분), 손목 롤 지터, 조 좌표계 오프셋 교대 추정, 해상도 비례 RANSAC 임계를 적용해 2.95 px.
- 남은 오차의 원인: 조는 큰 물체라 차분 블롭 무게중심이 시점마다 다른 3D 점에 대응한다. **다음 개선(12/3 병행)**: 조 CAD(`SO101_CupClaw_v6_Moving_Jaw.stl`) 표면 샘플을 현재 P로 투영해 예측 차분 무게중심과 맞추는 분석-합성(analysis-by-synthesis) 비선형 정제다. 마커는 여전히 쓰지 않는다. 실기는 640×480 원해상도에서 보정한다.

**(3) T(3) 기하 이송 독립 검증** (`vision/sim/outputs/t3_geometric_transport_nominal_seed42.json`, 보지 못한 오프셋 24개)

| 조건 | FK 정렬 오차 p50 / p90 (명령 claw ↔ 초기 컵 xy) |
|---|---|
| 이송 없음 | 40.5 / 62.9 mm |
| **GT t 이송 (오라클)** | **1.35 / 1.62 mm** |
| GT 위치 재계획 전문가 | 1.22 / 1.32 mm |
| 추정 t̂ 이송 (자기보정 P + Stage 0 검출) | 13.2 / 21.4 mm (전체), 10.7 / 16.3 mm (접촉 없는 17개) |

- **이송 자체는 정확하다**(오라클이 전문가 재계획과 같은 수준이며 G5 기준 p90 ≤ 5 mm 통과). IK 최대 잔차는 1.38 mm로, 컵축 유지 항과의 절충 때문에 1 mm 기준을 소폭 넘는다. 1 mm 초과 행은 원 명령으로 폴백하므로 안전하다.
- **t̂ 오차 분해**(접촉 없는 17개): GT P를 쓰면 p50 **4.2** / p90 **8.2 mm**, 자기보정 P를 쓰면 p50 11.3 / p90 15.4 mm다. → **현재 병목은 자기보정 정확도**다. 검출기 개선 경과: Stage 0 64격자 E 무게중심(19.5 mm, 정규화 풀링 때문에 이동량이 x 0.75배, y 0.57배로 압축) → 128 px 원해상도 정제 → 빨대(약 1.4 px 폭) 3×3 열림 제거(GT P 기준 4.2 mm). 위상 상관 정합(28 mm)은 기각했다.
- **시뮬 배치 한계(정책과 무관)**: y ≤ −0.015 m에서는 컨베이어 도착 중 컵이 대기 자세 claw 패드와 부딪혀 최대 40 mm 밀리고, 위에서 볼 때 claw가 컵을 일부 가린다. 이 오프셋들에서는 GT 재계획 전문가도 실패한다. 물리 픽업 SR(`picked_from_belt`)은 이송 유무와 무관하게 94 %(접촉 없는 셋)로, CupClaw의 개방 폭이 넓어 판별력이 없다. **G5 판정은 FK 정렬 오차로 하고, SR은 참고값으로 둔다.**
- **12/2 MVP 컷라인 판정**: 기하 이송(DLS-IK) ✅. Stage 0 검출 + GT P ✅(p90 8.2 mm, G2 종이컵 기준 p90 ≤ 8 mm 경계). **자기보정 P 경로 ❌**(p90 15.4 mm). → 12/3에는 Stage 1 학습과 병행해 보정 정제(CAD 분석-합성)를 진행한다. 분기점 D(7.2)의 폴백 ②("Stage 0 마스크 + T(3)")는 보정 정확도가 개선되어야 성립한다.

### 7.7 Stage 0 지연 — AC 고정 조건 재측정 (`vision/sim/outputs/bvc_stage0_latency_x86_proxy.json`)

조건: AC(BatteryStatus = 2), 전원 모드 "최고 성능" 오버레이(`ded574b5…`, 측정 중에만, 측정 후 `00000000…`으로 원복 확인), P코어 논리 0~3 고정(CPU Set EfficiencyClass 최대), 우선순위 High, OMP/OPENBLAS/MKL = 4, ORT intra_op 4 / inter_op 1, 워밍업 16 + 측정 200. 이 노트북에는 "고성능" 구성표가 없어("균형 조정"만 있음) 전원 모드 오버레이로 대체했다.

| 그래프 | 4스레드 p50 / p95 | 1스레드 p50 |
|---|---|---|
| **BVC Stage 0 듀얼캠** (39 KB) | **1.17 / 1.90 ms** | 2.33 ms |
| ResNet-18 L1-L3 + ORF 정책 그래프 (기준선, 39.3 MB) | 5.26 / 6.26 ms | 17.08 ms |

- **판정: p50 1.17 ms ≤ 2.0 ms → space-to-depth 최적화는 건너뛴다**(사용자 지시). ResNet 기준선 5.26 ms가 Step 3 기록 5.55 ms를 재현하므로, 1.2절의 13.15 ms와 통합 테스트의 9.7 ms 실패는 **배터리 + 균형 모드 탓**으로 결론 낸다(같은 코드, 조건만 다름).
- Stage 1 트렁크와 헤드가 남은 예산 약 0.8 ms(BVC 전체 2.0 ms 목표) 안에 들어가야 한다. Pi 5 실측은 여전히 미측정이다.

### 7.8 조 CAD 분석-합성 보정 — 깨끗한 조명 + 도메인 랜덤화 결과 (`vision/sim/outputs/handeye_t3_accuracy_cad.json`)

**방법**: `JawSilhouetteModel`이 가동 조 STL(MuJoCo 배치와 μm 단위 일치)과 가림 물체(고정 조 + 그리퍼 서보 STL)를 현재 P로 깊이 순서 래스터화(cv2.fillPoly, painter's algorithm)한다. 열림·닫힘 가시 실루엣의 XOR로 차분 블롭 무게중심을 예측하고, 관측과 앵커 투영 사이의 시점 의존 편향을 빼서 RANSAC-DLT를 반복한다(고정점 8회). 관측은 무가중 마스크 무게중심(상대 임계 0.15)을 쓰고, 그림자 필터(색도 불변 + 밝기 비율 0.2~0.92)로 그림자 변화를 거른다. GT P를 쓴 예측 오차는 가림 모델 없이 1.19 px, 가림 모델을 넣으면 0.89 px(중앙값 약 0.33)였다. 마커·자는 여전히 쓰지 않는다.

| 조건 (조명 배율 / 색온도 / 메인 그림자) | GT P 대비 격자 오차 128 px 평균 (p90) | 재투영 오차 (128 px) | SVD 조건수 | t̂ p90, 접촉 없는 18개 (추정 P / GT P) | t̂ p90, 전체 24개 |
|---|---|---|---|---|---|
| clean (1.0 / 6500 K / on) | **0.38** (0.67) | 0.24 | 6.37 | **10.6** / 10.0 mm | 17.3 mm |
| dr1 (0.98 / 4490 K / on) | **0.31** (0.43) | 0.19 | 3.96 | **9.6** / 10.0 mm | 17.6 mm |
| dr2 (0.37 / 3413 K / off) | **0.50** (0.74) | 0.40 | 3.16 | **7.9** / 8.2 mm | 27.6 mm |
| dr3 (0.73 / 5541 K / on) | **0.38** (0.70) | 0.30 | 4.12 | **6.0** / 6.3 mm | 17.5 mm |

- **보정 기준(< 1 px) 4/4 통과.** 이전(2.95 px) 대비 6~9배 개선이다. 조명이 어두워지거나(×0.37) 그림자가 켜져도 0.5 px 이하를 유지한다. 이제 추정 P와 GT P의 t̂가 거의 같으므로, **보정은 더 이상 병목이 아니다.**
- **t̂ p90 ≤ 10 mm**: 접촉 없는 오프셋 기준 DR 3/3 통과, clean은 10.6 mm로 **0.6 mm 초과**(GT P로도 10.0 mm, 즉 검출기 한계). 전체 24개 기준으로는 4/4 미통과(17~28 mm)다. 초과분은 7.6절의 시뮬 배치 문제(y ≤ −0.015 m에서 컵이 대기 자세 claw와 접촉해 밀리고 가려짐, +y에서 상단 캠 화면 위쪽 경계 잘림)이며, GT P로도 같은 오차가 나므로 보정과는 무관하다.
- `cam3_workzone`은 모든 조건에서 사용 불가 판정이다(근거리 과대 블롭). 실기에서는 카메라 재배치가 필요하다.

### 7.9 최종 CAD 반영 (2026-11-30)

- **그리퍼 고정 조·가동 조 최종본**(`*_PRINT_3.stl`): 기존 시뮬 에셋과 삼각형·표면적·부피가 같고 강체 정합 잔차가 1e-5 mm다. 출력용 회전(고정 조 90°, 가동 조 180°)만 다르므로 시뮬 그리퍼와 CAD 보정 모델은 그대로 유효하다.
- **LidCatch 최종본**(`LidCatch_Fixed_Final_PRINT_1.stl`, 일체형 고정, `vision/sim/assets/gripper/`에 복사): `custom_lidcatch` 모드를 새 형상(시각 메시 + 단면 실측 박스 충돌 6개, 걸림면은 `hook_pry_lip`/`hook_pry_vertical` 이름 유지)으로 교체했다. 기존 2부품 형상은 `custom_lidcatch_legacy`로 보존했다(Step 2/3 재현용). `daiso_l_hook`(기본·12/4 게이트)과 `cinema_sim_config.yaml`은 변경하지 않았다.
- **전문가 경로 호환성 (6오프셋 실측)**:

  | 형상 / 결합 방식 | 박리 | 뚜껑 수거 | 붓기 비율 | 전체 SR |
  |---|---|---|---|---|
  | 레거시 (기존 웨이포인트) | 100 % | 100 % | 0.88 | 50 % |
  | 최종본 + 기존 깊은 결합 | 100 % | 50 % | 0.29 | 0 % (컵 몸통이 타워 정면과 충돌해 컵 낙하·액체 손실) |
  | 최종본 + 얕은 결합 (현재 코드) | 33 % | 33 % | 0.46 | 0 % |
  | 최종본 + 측면 보정 −12/−20 mm (실험) | 0~17 % | 0~17 % | 0.03~0.44 | 0 % |

- **원인**: (1) 최종 머리부의 상단 립이 타워 정면보다 약 8.5 mm만 돌출해, 레거시처럼 깊게 걸면 컵 몸통이 타워에 부딪힌다. (2) 머리부 폭이 ±22.7 mm(레거시 ±52 mm)로 좁은데, 시뮬에서 쥔 컵이 claw 안에서 약 6° 기울어 뚜껑이 결합 높이에서 측면으로 18~25 mm 벗어나고, 머무는 동안 계속 커진다(IK 오차 < 0.4 mm, 팬 축 오차 약 0이므로 팔 문제가 아님).
- **결론**: 형상 반영은 끝났지만 **최종 LidCatch에 맞는 결합 동작은 아직 미정**이다. 설계 의도(뚜껑 진입 방향과 깊이, 홈 z 176~179 mm의 용도)를 확인한 뒤 전문가 경로를 다시 설계해야 한다. 컵 기울기는 실기에서도 같은 위험이므로, 결합 직전 측면 정렬(비전 피드백)이 필요할 가능성이 높다.

#### 7.9.1 설계 의도(평평한 걸쇠에 림을 걸친 뒤 위→아래 누름) 반영 결과 (2026-11-30)

- 구현: `custom_lidcatch` 전문가 경로를 "걸쇠 위 12 mm로 이동 → 뚜껑 실측 위치로 2회 온라인 정렬(목표 겹침 3.5 mm, 측면 중앙) → 85 mm 수직 누름(빨대 58 mm까지 빠지도록)"으로 바꿨다. 시뮬 정렬은 물리 상태를 쓰고, 실기에서는 카메라 추정으로 대체한다. 후퇴·우회점은 타워 회피를 위해 로컬 +x로 30 mm 띄웠다. 정적 웨이포인트를 순회하는 기존 코드(`watch_sim`, Step 2)와의 호환을 위해 온라인 보정은 `rollout_expert_episode` 안에서만 한다.
- 6오프셋 결과: 스냅핏 해제 **6/6**, 붓기 비율 0.75~1.0, 종이컵 통 4/6. 하지만 **뚜껑 수거는 1/6**, 전체 SR은 0/6이다.
- 렌더(`drawing-vla/outputs/cinema/lidcatch_viz/lidcatch_final_press_render.png`)로 확인한 원인: 해제 직후 뚜껑이 걸쇠에 남지 않고 컵 위에 얹힌 채 같이 내려간다. 겹침 3.5 mm로는 뚜껑을 붙잡을 수 없다.
- **설계상 근본 제약**: 컵 윗벽이 걸쇠 끝을 지나 내려가려면, 림이 걸쇠 위에 겹칠 수 있는 깊이가 림 돌출량(뚜껑 림 반경 − 컵 윗반경) 이하여야 한다. 시뮬 뚜껑은 5.2 mm이고, `cinema_sim_config.yaml` 주석 기준 실물 CGV 뚜껑은 **약 2 mm**다. 강체 컵이라면 실물에서는 1~2 mm만 걸린다. 종이컵 벽이 눌려 휘는 효과(시뮬 강체 컵으로는 재현 불가)에 기대지 않는 한 걸림이 매우 불안정하다.

### 7.10 결정: 뚜껑 분리는 다이소 갈고리 (2026-11-30)

- 최종 LidCatch(3D 프린트)는 쓰지 않는다. 몇 mm 단위의 정밀 결합이 필요하고(7.9.1), 출력 비용이 들며, 단순화 원칙에도 어긋나기 때문이다. 시뮬의 `custom_lidcatch`/`custom_lidcatch_legacy`는 보조 모드로만 남기고 더 개발하지 않는다.
- 12/4 시뮬 게이트와 이후 학습·시연 데모는 `daiso_l_hook`(기본 모드, `cinema_sim_config.yaml` 무변경)로 진행한다.
- 팀 저장소 확인 결과(`origin/dev`, PR #15) 팔 담당(A)은 별도의 "3D 프린트 고리 + 스커트 아래 걸고 내리며 기울이기" 방식을 `arm/cup_arm.py`에 구현해 두었다. **다이소 갈고리로의 변경은 A와 합의가 필요하다(팀 합의 필요).**
- **[12/1 갱신] 이 결정은 회의에서 바뀌었다.** 실기 뚜껑 분리는 다이소 갈고리가 아니라 **3D 프린트 걸쇠**로 뚜껑을 열고, 이어서 **고정 판자 밑을 지나가며** 뚜껑·빨대를 걸어 떨어뜨린다 ([arm/README.md](../../arm/README.md)). 시뮬의 `daiso_l_hook` 모드를 실기 방식에 맞출지는 D가 정한다.

### 7.11 결정: 역전파 없는 실시간 학습 구조 (2026-11-30)

- **사전학습(역전파)을 없앤다.** DTRA의 Zero-Autograd 원칙을 비전까지 일관되게 적용한다. 2.3절의 Stage 1(역전파 트렁크·VICReg·FiLM 헤드)은 폐기하고, 관련 코드(`SensorimotorTrunk`, `ReafferenceHead`, 손실 함수, `train_baby_visual_cortex.py`)를 삭제했다. edu10 학습 단계도 없어진다.
- 대체 구성:
  - 망막층 = Stage 0 고정 필터 (변경 없음)
  - 팔 마스크(M_self) = CAD + 기구학 + 그리퍼 개폐 자기보정 P로 **계산**. 움직임 기반 교사 타깃은 GT 대비 IoU가 0.2~0.55에 그쳐 기각했다.
  - 컵 검출 = Stage 0 차분 + 실시간 배경 갱신 + T(3) (시뮬 GT P 기준 t̂ p50 약 4 mm)
  - 컵 종류·OOD = Stage 0 특징 + 1-shot 등록 (투명 컵에서 부족하면 그 부분만 ResNet 폴백)
  - 동작 = 시연(팔 담당 teach 자세) 1-shot 등록 + B-spline 실행 + RLS 온라인 적응
- 한계: 이 구조에서 시간이 갈수록 좋아지는 것은 "기억(1-shot 셀)·계층·실행 보정"이고, "보는 특징 자체"는 고정이다. 특징까지 발달시키는 것(Hebbian·Oja 국소 학습, 하루 단위 PCA/SVD 닫힌 해 재계산 = "수면 정리")은 캡스톤 이후 연구 트랙으로 둔다.
- 옹알이 데이터(1.16 GB)는 팔 마스크 계산 검증과 실시간 배경 모델 검증용으로 계속 쓴다.

### 7.12 팔 자기 마스크를 학습 없이 계산 (2026-11-30)

- `vision/self_mask.py`의 `ArmSelfMask`: 팔 CAD 17개 메시(MJCF와 같은 배치)를 `SO101Kinematics.body_frames(q)` 자세로 옮기고, 그리퍼 개폐 자기보정 P로 투영해 칠한다. 학습과 라벨이 모두 없다.
- 시뮬 GT(세그멘테이션) 대비 IoU, 무작위 자세 30개, 128² / 32² 기준:

  | 모드 | cam1 정답 P | cam3 정답 P | cam1 자기보정 P | 시간 (x86, 참고) |
  |---|---|---|---|---|
  | `mask()` (꼭짓점 군집화 6 mm, 삼각형 9,130개) | 0.82 / **0.85** | 0.88 / **0.91** | 0.70 / **0.72** | 10~19 ms |
  | `mask_hulls()` (메시별 볼록 껍질 17개) | 0.73 / 0.75 | 0.80 / 0.80 | 0.64 / 0.66 | **0.9 ms** |

- 비교: 움직임 기반 자기지도 교사 타깃은 GT 대비 IoU 0.2~0.55였다(배경 중앙값에 팔이 섞이고, 그림자, 32²에서 얇은 팔). G1 기준(cam1 ≥ 0.70, cam3 ≥ 0.75)을 정밀 모드는 정답 P와 자기보정 P(cam1) 모두에서 통과한다. 자기보정 P에서 떨어지는 폭(0.85 → 0.72)은 보정 잔차(약 0.4 px) 때문이다.
- 손목 캠은 카메라가 그리퍼에 고정돼 있어 자기 영역이 그리퍼 각도에만 의존한다. 고정 캠 P 대신 "그리퍼 기준 카메라 자세"가 필요하므로 실기 단계로 미룬다.
- 테스트: `vision/tests/test_self_mask.py`(3개: 링크 자세 일관성, 볼록 껍질이 정밀 실루엣을 덮는지, 팔이 움직이면 마스크가 바뀌는지).

### 7.13 컵 찾기 — 학습 없이 배경 비교 (2026-11-30)

- `vision/cup_detector.py`의 `CupDetector`(NumPy + OpenCV, Pi용): 빈 벨트 배경과 비교 → 그림자(색은 같고 **더 어두워진** 픽셀) 제외 → 배경 촬영 뒤 **팔이 달라진 자리만** 제외(`ArmSelfMask`) → 최대 덩어리 + 3×3 열림(빨대 제거) → 경계 잘림 거부(경계 픽셀 수 / √면적 > 0.5) → 가중 무게중심. 컵·팔이 아닌 픽셀은 배경을 천천히 따라간다(α = 0.05).
- 시뮬 결과 (`vision/sim/outputs/cup_detector_eval.json`, 자기보정 P, 광선-평면 t̂, 보지 못한 오프셋 24개 전부 검출):

  | 조건 | t̂ p50 / p90, 접촉 없는 18개 | 전체 24개 p50 / p90 |
  |---|---|---|
  | 기본 조명 | 4.8 / 7.5 mm | 5.6 / 19.2 mm |
  | dr1 (4490 K, 그림자) | 4.8 / 6.9 mm | 6.2 / 19.4 mm |
  | dr2 (밝기 ×0.37, 3413 K) | 3.4 / **11.2** mm | 4.6 / 21.3 mm |
  | dr3 (밝기 ×0.73, 그림자) | 3.7 / 6.3 mm | 4.3 / 19.1 mm |
  | 서서히 35 % 어두워짐, 배경 갱신 켬 / 끔 | 3.4 / 7.5 · 3.7 / 6.5 mm | 3.8 / 22.2 · 4.1 / 21.8 mm |

- 접촉 없는 오프셋에서 t̂ p90 ≤ 10 mm 기준은 5개 조건 중 4개 통과다. 아주 어두운 dr2만 11.2 mm다. 전체 기준의 큰 p90은 7.6절의 시뮬 배치 문제(대기 자세 claw와 컵 접촉)다.
- 개발 중 고친 버그 2개: (1) 그림자 필터가 밝기 비율을 양방향으로 봐서 **어두운 벨트 위 흰 뚜껑을 그림자로 지움**(p50 15.8 → 4.8 mm). (2) 정지한 팔까지 마스크로 지워 **그리퍼 옆 컵 가장자리가 깎임**(8.2 → 4.8 mm). 처음 보고한 "배경 갱신으로 오차 절반" 효과는 (1) 버그 탓이었다. 수정 후 고른 35 % 감광에서는 갱신을 켜든 끄든 차이가 없다(상대 임계가 흡수). 배경 갱신은 국소 조명 변화 대비용으로 둔다.
- 테스트: `vision/tests/test_cup_detector.py` 6개(중심, 그림자 무시, 팔 제외, 배경에 있는 정지 팔은 그대로, 경계 잘림 거부, 감광 적응).
