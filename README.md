# TFLite Micro INT8 CNN 추론 최적화 (Cortex-M4F)

Arduino Nano 33 BLE에서 MNIST INT8 CNN 한 장 추론 시간을 **235.1 ms → 90.4 ms (-61.5%)** 로 줄인 프로젝트입니다. 모델은 바꾸지 않고, TFLite Micro와 CMSIS-NN 커널 코드와 빌드 설정만 손댔습니다. 정확도는 모든 단계에서 100/100을 유지했습니다.

2026-1 임베디드시스템설계 기말 프로젝트 · 개인 · 기술: C/C++, CMSIS-NN, ARM DSP intrinsic, DWT 사이클 카운터

- 보드: Arduino Nano 33 BLE (nRF52840, Cortex-M4F @ 64MHz)
- 모델: INT8 양자화 CNN (3×3 conv 5단 → GAP → FC, 10분류)
- 측정: 100장 평균, DWT 사이클 카운터로 레이어별 측정

## 결과

| 단계 | 적용 내용 | 추론 시간 | 누적 절감 |
|---|---|---|---|
| 0차 기준 | 변경 없음 | 235.1 ms | — |
| 1차 | 파일별 pragma O3 + 4-row unrolling + `__restrict` | 197.5 ms | -16.0% |
| 2차-A | `platform.local.txt`로 전체 빌드 O3 + `-ffast-math` (1차 수동 unrolling은 원복) | 137.6 ms | -41.5% |
| 2차-B | MEAN(GAP) fast path + DSP 누산 + 나눗셈→곱셈 치환 | 129.2 ms | -45.0% |
| 2차-C | Zero-skip convolution (배경 패치 im2col 생략) | 128.8 ms | -45.2% |
| 2차 최종 | 필터 가중치 flash → SRAM 복사 | 112.5 ms | -52.1% |
| 3차-A | SRAM 복사 때 필터를 q15로 미리 펼쳐 두고, 커널의 int8→q15 풀기(`__SXTB16`/`__PKH`)를 루프에서 제거 | 91.4 ms (측정 빌드) | -61.1% |
| **3차 최종** | 프로파일링 코드를 `PROFILE` 매크로로 분리한 배포 빌드 | **90.4 ms** | **-61.5%** |

### 효과가 없거나 오히려 느려진 시도

| 시도 | 결과 | 원인 |
|---|---|---|
| 수동 4-row unrolling (전체 O3 환경) | 137 → 166 ms | 레지스터 부족으로 스택 spill |
| 4-column GEMM | 128 → 137 ms | 같은 이유 (호출 수는 절반) |
| zero 컬럼 1-col 경로 | 변화 없음 | `SMLAD`는 0을 곱해도 1사이클 고정 |

가장 무거운 `mat_mult` 구간은 175 ms에서 72 ms로 줄었습니다. 2차까지의 자세한 분석은 [최적화_최종_정리.md](최적화_최종_정리.md)에 있습니다.

## 고친 파일

| 파일 | 내용 |
|---|---|
| `src/tensorflow/lite/micro/kernels/reduce_common.cpp` | MEAN fast path 진입 조건 수정, `__SXTB16` 4채널 누산, 역수 곱셈 |
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_convolve_s8.c` | Zero-skip convolution, 필터 SRAM 복사와 q15 사전 packing |
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_nn_mat_mult_kernel_s8_s16.c` | 미리 펼친 q15 필터를 바로 읽는 경로 |
| `src/third_party/cmsis_nn/Include/arm_nnsupportfunctions.h` 외 | 측정용 계측 코드를 `PROFILE` 매크로로 분리 |
| `src/tensorflow/lite/micro/micro_profiler.cpp` | `%lu` → `%u` 출력 버그 수정 |
| `project/project_baseline/project_baseline.ino` | 측정용 스케치 (DWT 사이클 측정, 100장 정확도·시간) |

## 실행 방법

1. 이 폴더를 Arduino `libraries/` 아래에 두어 라이브러리로 씁니다 (원본 TFLM Arduino 라이브러리 대신).
2. 전체 빌드 O3를 쓰려면 [`project/platform.local.txt`](project/platform.local.txt)를 Arduino mbed_nano 코어 폴더에 복사합니다 (최종 제출본 설정).
3. `project/project_baseline/project_baseline.ino`를 Nano 33 BLE에 올리고 시리얼 모니터(115200)로 결과를 봅니다.

## 문서

| 파일 | 내용 |
|---|---|
| [최적화_최종_정리.md](최적화_최종_정리.md) | 단계별 결과, 성공·실패 이유, 하드웨어 한계 분석 |
| [최적화_전체_요약.md](최적화_전체_요약.md) | 요약본 |
| [ANALYSIS.md](ANALYSIS.md) | TFLM → CMSIS-NN 호출 흐름 분석 |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | 진행 기록 |
| [README_tflm_arduino.md](README_tflm_arduino.md) | 원본 TFLite Micro Arduino 라이브러리 README |

## 라이선스

원본 [tensorflow/tflite-micro-arduino-examples](https://github.com/tensorflow/tflite-micro-arduino-examples)는 Apache License 2.0이며, 이 저장소도 같은 라이선스를 따릅니다 ([LICENSE](LICENSE)).

## 피드백

보시고 의견이 있으면 [피드백 남기기](https://github.com/pangjae1207/tflm-cnn-inference-optimization/issues/new?template=feedback.yml)로 편하게 남겨 주세요. 좋았던 점, 아쉬운 점, 질문 모두 환영합니다.
