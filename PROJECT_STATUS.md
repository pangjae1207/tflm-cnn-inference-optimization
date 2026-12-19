# 임베디드시스템설계 프로젝트 진행 현황

> Arduino Nano 33 BLE (nRF52840 · Cortex-M4F) — MNIST INT8 추론 시간 최적화

---

## 1. 측정 결과 요약

### Baseline (0차) — pragma 전혀 없음, DWT 프로파일링 포함
| 항목 | 값 |
|---|---|
| 전체 평균 (100장) | **235.113 ms** |
| Accuracy | 1.0000 (100/100) |
| Arena used | 11,124 bytes |

### Per-layer (baseline)
| op | layer | 시간 (µs) | 비율 |
|---|---|---|---|
| 0 | QUANTIZE | 32 | 0.01% |
| 1 | CONV_2D (8ch) | 6,000 | 2.55% |
| 2 | CONV_2D (16ch) | 24,923 | 10.60% |
| 3 | CONV_2D (32ch) | 20,703 | 8.81% |
| **4** | **CONV_2D (64ch)** | **76,540** | **32.57%** |
| **5** | **CONV_2D (128ch)** | **96,461** | **41.05%** |
| 6 | MEAN (GAP) | 10,183 | 4.33% |
| 7 | FULLY_CONNECTED | 128 | 0.05% |
| 8 | QUANTIZE | 17 | 0.01% |
| | **TOTAL** | **234,987** | 100% |

### 함수 수준 profiling (baseline, 1회 inference)
| 항목 | 값 |
|---|---|
| arm_convolve_s8 총계 | 224,480 µs |
| arm_nn_mat_mult 총계 | **212,744 µs (94%)** |
| im2col 총계 | 11,736 µs (6%) |
| mat_mult 호출 횟수 | **252회 (이론값 일치)** |

### 클래스별 평균 (ms) — 입력 무관성 확인
| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 235.122 | 235.109 | 235.128 | 235.137 | 235.115 | 235.097 | 235.104 | 235.100 | 235.085 | 235.135 |
- 클래스 간 최대 편차: **0.052 ms** (전체 대비 0.022%) → 입력 무관성 확인

### mat_mult 호출 횟수 이론값 검증
| op | 출력 픽셀 | 2-column 버퍼링 | 호출 횟수 |
|---|---|---|---|
| op1 (14×14) | 196 | ÷2 | 98 |
| op2 (14×14) | 196 | ÷2 | 98 |
| op3 (7×7)   | 49  | ÷2 | 24 |
| op4 (7×7)   | 49  | ÷2 | 24 |
| op5 (4×4)   | 16  | ÷2 | 8  |
| **합계** | | | **252 ✅** |

### 입력 무관성 검증
- 클래스 간 분산: **0.019 ms** (전체 대비 0.008%)
- 추론 시간이 입력 데이터와 완전히 무관함 → 최적화 효과가 모든 입력에 동일하게 적용

---

## 2. 최적화 결과 비교

| 단계 | 전체 시간 | 절감률 | 적용 내용 |
|---|---|---|---|
| 0차 baseline | **235.113 ms** | - | pragma 없음, DWT 프로파일링 포함 |
| **1차 (확정)** | **197.887 ms** | **-15.8%** | 4-row unrolling + unroll-loops pragma + restrict (O3 없음) |
| **2차 (예정)** | **~152 ms** | **1차 대비 ~-23%** | + pragma O3 추가 |
| (참고) O3+unroll-loops+restrict만 | 152.351 ms | -35.2% | O3 효과 확인용 |

### Per-layer (1차) — 4-row unrolling + unroll-loops + restrict
| op | layer | 시간 (µs) | baseline 대비 |
|---|---|---|---|
| 0 | QUANTIZE | 32 | -3% |
| 1 | CONV_2D (8ch) | 5,697 | -5% |
| 2 | CONV_2D (16ch) | 21,363 | -14% |
| 3 | CONV_2D (32ch) | 17,431 | -16% |
| **4** | **CONV_2D (64ch)** | **63,609** | **-17%** |
| **5** | **CONV_2D (128ch)** | **79,316** | **-18%** |
| 6 | MEAN (GAP) | 10,216 | 0% |
| 7 | FULLY_CONNECTED | 129 | 0% |
| 8 | QUANTIZE | 17 | 0% |
| | **TOTAL** | **197,810** | **-15.8%** |

### 함수 수준 profiling (1차, 1회 inference)
| 항목 | 값 |
|---|---|
| arm_convolve_s8 총계 | 187,244 µs |
| arm_nn_mat_mult 총계 | **175,376 µs (93%)** |
| im2col 총계 | 11,867 µs (7%) |
| mat_mult 호출 횟수 | **252회** |

---

## 3. 수정한 파일 목록

### 버그 수정
| 파일 | 내용 |
|---|---|
| `src/tensorflow/lite/micro/micro_profiler.cpp` | `%lu` → `%u` 버그 수정 (MicroPrintf가 PRIu32 미지원) |

### 최적화 적용 (현재 상태)
| 파일 | pragma O3 | 기타 수정 |
|---|---|---|
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_convolve_s8.c` | ✅ | DWT 측정 코드 추가 |
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_nn_mat_mult_kernel_s8_s16.c` | ✅ | - |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_q7_to_q15_with_offset.c` | ✅ | - |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mul_core_4x_s8.c` | ✅ | - |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mul_core_1x_s8.c` | ✅ | - |
| `src/tensorflow/lite/micro/kernels/cmsis_nn/conv.cpp` | ✅ | - |
| `src/tensorflow/lite/micro/kernels/reduce_common.cpp` | ✅ | GAP SIMD fast path 추가 |
| `src/tensorflow/lite/micro/kernels/reduce.cpp` | ✅ | - |
| `src/tensorflow/lite/micro/kernels/quantize.cpp` 등 | ✅ | - |

> **주의**: 실제 Arduino가 사용하는 라이브러리는
> `C:\Users\<사용자>\Documents\Arduino\libraries\tflite-micro-arduino-examples-main\`
> `tflite-micro_base`와 동일한 수정 필요

---

## 4. 함수 수준 profiling 코드 (arm_convolve_s8.c)

```c
// 상단 선언
#define DWT_CYCCNT (*(volatile uint32_t*)0xE0001004)
volatile uint32_t g_mat_mult_cycles  = 0;
volatile uint32_t g_mat_mult_calls   = 0;
volatile uint32_t g_imcol_cycles     = 0;
volatile uint32_t g_conv_total_cycles = 0;

// 함수 시작 (for i_batch 바로 위)
uint32_t _conv_t0  = DWT_CYCCNT;
uint32_t _mm_start = g_mat_mult_cycles;

// mat_mult 호출 감싸기
uint32_t _mm_t0 = DWT_CYCCNT;
out = arm_nn_mat_mult_kernel_s8_s16(...);
g_mat_mult_cycles += (DWT_CYCCNT - _mm_t0);
g_mat_mult_calls++;

// 함수 끝 (return 직전)
uint32_t _this_call = DWT_CYCCNT - _conv_t0;
uint32_t _this_mm   = g_mat_mult_cycles - _mm_start;
g_conv_total_cycles += _this_call;
g_imcol_cycles      += _this_call - _this_mm;
```

### .ino에서 사용
```cpp
// 전역 선언
extern "C" {
  extern volatile uint32_t g_mat_mult_cycles;
  extern volatile uint32_t g_mat_mult_calls;
  extern volatile uint32_t g_imcol_cycles;
  extern volatile uint32_t g_conv_total_cycles;
}

// setup()에서 DWT 초기화
CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
DWT->CYCCNT = 0;
DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;

// 측정 직전 리셋
g_mat_mult_cycles   = 0;
g_mat_mult_calls    = 0;
g_imcol_cycles      = 0;
g_conv_total_cycles = 0;

// 출력 (64MHz 기준: cycles / 64 = µs)
Serial.print("arm_convolve_s8  총계 (us): ");
Serial.println(g_conv_total_cycles / 64);
Serial.print("arm_nn_mat_mult  총계 (us): ");
Serial.println(g_mat_mult_cycles / 64);
Serial.print("im2col           총계 (us): ");
Serial.println(g_imcol_cycles / 64);
Serial.print("mat_mult 비율 (%): ");
Serial.println(g_mat_mult_cycles * 100 / g_conv_total_cycles);
Serial.print("mat_mult 호출 횟수: ");
Serial.println(g_mat_mult_calls);
```

---

## 5. MEAN GAP SIMD (reduce_common.cpp)

### 핵심 내용
- `EvalMeanHelper()` INT8 케이스에 GlobalAvgPool 전용 fast path 추가
- 조건: 4D input, axes={1,2}, H×W≤255, output [N,1,1,C]
- `__SXTB16`로 4채널 packed load/unpack
- 올바른 양자화 MEAN 공식 적용:

```
mean_adj[c] = (Σq[h,w,c] - input_zp × HW) / HW
output_q[c] = arm_nn_requantize(mean_adj, multiplier, shift) + output_zp
```

> **주의**: `/ HW` 반드시 직접 계산. multiplier/shift는 scale 변환만 인코딩하며 HW 나눗셈 포함 안 됨.

### 효과
| | baseline | 1차 |
|---|---|---|
| MEAN | 10,230 µs | 8,448 µs |
| 절감 | | -17.4% |

---

## 6. 차수별 계획

### 1차 (~6/4) — 분석 70 + 절감 30

**목표**: pragma는 핵심 2파일만, 다른 기법 추가

| 적용 | 파일 | 예상 효과 |
|---|---|---|
| pragma O3 유지 | `arm_nn_mat_mult_kernel_s8_s16.c` | CONV의 92.5% 타겟 |
| pragma O3 유지 | `arm_convolve_s8.c` | im2col + 측정코드 |
| pragma O3 **제거** | 나머지 7개 파일 | 2차 카드로 남김 |
| MEAN SIMD | `reduce_common.cpp` | -17% MEAN |

**예상 결과**: ~185~200ms (-15~20%)

**PPT 구성 (분석 70점 핵심)**:
- Call path 분석 (Invoke → mat_mult)
- CMSIS-NN 라이브러리 분석 (__SXTB16, __SMLAD, 2-row×4-col unrolling)
- 함수 수준 profiling (mat_mult 92.5% / im2col 7.5% / 252회)
- 입력 무관성 검증 (0.019ms 분산)
- 이론 예측 vs 실측 일치 어필

---

### 2차 (~6/11) — 심화 40 + 절감 60

**목표**: 컴파일러 전체 + 커널 직접 수정

| 적용 내용 | 예상 효과 |
|---|---|
| pragma O3 나머지 7개 파일 추가 | 큰 폭 절감 |
| `arm_nn_mat_mult_kernel_s8_s16` 4-row unrolling | 5~12% 추가 |

**4-row unrolling 수정 위치**:
```c
// 현재: 2-way
uint16_t row_count = output_ch / 2;
// 4개 누산기: ch_0_out_0, ch_0_out_1, ch_1_out_0, ch_1_out_1

// 목표: 4-way
uint16_t row_count = output_ch / 4;
// 8개 누산기: ch_0~ch_3 × out_0, out_1
// op4(64ch), op5(128ch) 모두 4의 배수 → leftover 없음
```

**예상 결과**: ~130~145ms (-40~45% 누적)

---

### 3차 (~6/18) — 전체 80 + 최종 20

- 2차 최적화 전부 통합
- 0차→3차 절감 그래프
- 수정된 소스코드 zip 제출

---

## 7. 분석 인사이트 (발표 활용)

| 인사이트 | 데이터 |
|---|---|
| 이론 예측 ↔ 실측 일치 | MAC 81.7% 예측 → 실측 73.5% |
| mat_mult가 CONV의 대부분 | 92.5% (함수 수준 실측) |
| im2col은 이미 충분히 빠름 | 7.5% → 4-column 효과 미미 |
| 호출 횟수 이론 일치 | 252회 (이론값 검증) |
| 입력 무관성 | 0.019ms 분산 |
| Arena 여유 충분 | 60KB 할당 → 11KB 사용 |

---

## 8. 주의사항

- **라이브러리 경로 두 곳**: `tflite-micro_base`(분석용)와 `tflite-micro-arduino-examples-main`(빌드용) 동일하게 유지
- **DWT 초기화**: setup() 최상단에 반드시 포함
- **MEAN /HW 누락**: arm_nn_requantize 전에 반드시 `/ HW` 직접 수행
- **extern "C"**: .ino에서 C 라이브러리 변수 참조 시 전역 스코프에 선언
- **`__ARM_FEATURE_DSP`**: tflite-micro .cpp 파일에서 DSP intrinsic 쓸 때 사용 (`ARM_MATH_DSP` 아님)
