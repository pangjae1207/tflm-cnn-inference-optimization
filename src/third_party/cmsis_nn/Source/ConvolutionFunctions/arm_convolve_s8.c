/*
 * Copyright (C) 2010-2022 Arm Limited or its affiliates.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_convolve_s8.c
 * Description:  s8 version of convolution using symmetric quantization.
 *
 * $Date:        19 April 2022
 * $Revision:    V.3.0.0
 *
 * Target Processor:  Cortex-M cores
 *
 * -------------------------------------------------------------------- */

#include "third_party/cmsis_nn/Include/arm_nnfunctions.h"
#include "third_party/cmsis_nn/Include/arm_nnsupportfunctions.h"

/* ── 함수 수준 profiling (DWT cycle counter) ──────────────
 * DWT_CYCCNT: Cortex-M4F 하드웨어 사이클 카운터 (64MHz = 1cycle=15.625ns)
 * 스케치 setup()에서 반드시 DWT 초기화 필요:
 *   CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
 *   DWT->CYCCNT = 0;
 *   DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;
 * ─────────────────────────────────────────────────────── */
#define PROF_CYCCNT (*(volatile uint32_t*)0xE0001004)
volatile uint32_t g_mat_mult_cycles = 0;   /* mat_mult 누적 사이클 */
volatile uint32_t g_mat_mult_calls  = 0;   /* mat_mult 호출 횟수   */
volatile uint32_t g_imcol_cycles    = 0;   /* im2col 누적 사이클   */
volatile uint32_t g_conv_total_cycles = 0; /* arm_convolve_s8 전체 */
volatile uint32_t g_skip_count = 0;        /* zero-patch skip 횟수 */
volatile uint32_t g_total_patches = 0;     /* 전체 패치 수 */

/* ── 계측 on/off ──────────────────────────────────────────
 * PROFILE 1 = 측정 빌드: DWT 사이클·패치 카운터 수집(per-layer/skip% 보고용)
 * PROFILE 0 = 배포 빌드: 모든 DWT 읽기·volatile 카운터 제거 → 실제 추론시간
 * 전역 변수 정의는 그대로 두어(.ino extern 링크 유지) 값만 0으로 남음.
 * ───────────────────────────────────────────────────────── */
#define PROFILE 1
#if PROFILE
  #define PROF_DECL(v)     uint32_t v = PROF_CYCCNT
  #define PROF_ADD(acc, v) (acc) += (PROF_CYCCNT - (v))
  #define PROF_INC(c)      ((c)++)
#else
  #define PROF_DECL(v)     ((void)0)
  #define PROF_ADD(acc, v) ((void)0)
  #define PROF_INC(c)      ((void)0)
#endif

/* ── [실험] 필터 가중치 flash→SRAM 복사 ───────────────────
 * mat_mult가 매 호출마다 필터 전체를 flash에서 재독출하는데,
 * nRF52840은 데이터 읽기가 instruction-cache를 안 타고 flash
 * wait-state를 문다. 필터를 SRAM(0-wait)으로 한 번 복사해
 * conv 시간이 줄면 flash 대역폭이 병목임을 확인할 수 있다.
 *
 * 버퍼 크기는 op4(32ch in × 3×3 × 64ch out = 18,432B)까지 커버.
 * 필터가 버퍼보다 크면(op5=73KB) 복사 없이 flash 그대로 사용.
 * 측정 끝나면 USE_SRAM_FILTER 0으로 끄면 원복.
 * ───────────────────────────────────────────────────────── */
#define USE_SRAM_FILTER 1
#define SRAM_FILTER_MAX_BYTES (64 * 3 * 3 * 128 * 2)  /* op5 q15 packing = 147,456 byte */
#if USE_SRAM_FILTER
static q7_t g_filter_sram[SRAM_FILTER_MAX_BYTES] __attribute__((aligned(4)));
volatile uint32_t g_filter_sram_hits = 0;   /* SRAM 복사가 적용된 conv 호출 수 */
#endif

/* ── [실험] weight packing ────────────────────────────────
 * 필터를 q15(16비트)로 미리 펼쳐 저장 → mat_mult inner loop의
 * read_and_pad(__SXTB16/__PKH) 풀기 과정을 통째로 제거.
 * g_filter_sram(73,728B)을 q15 버퍼로 재사용(op4 = 36,864B까지)
 * → RAM 추가 없음. q15라 2배 크기여서 op5(147KB)는 안 들어가
 *   int8 SRAM 경로로 자동 fallback.
 * 측정 끝나면 USE_PACKED_WEIGHT 0으로 끄면 원복.
 * ───────────────────────────────────────────────────────── */
#define USE_PACKED_WEIGHT 1
volatile uint32_t g_packed_hits = 0;   /* packing 적용된 conv 호출 수 */
/* 패킹 커널 (arm_nn_mat_mult_kernel_s8_s16.c에 정의) */
q7_t *arm_nn_mat_mult_kernel_s16_packed(const q15_t *input_a, const q15_t *input_b,
    const uint16_t output_ch, const int32_t *out_shift, const int32_t *out_mult,
    const int32_t out_offset, const int16_t activation_min, const int16_t activation_max,
    const uint16_t num_col_a, const int32_t *const output_bias, q7_t *out_0);

/**
 *  @ingroup Public
 */

/**
 * @addtogroup NNConv
 * @{
 */

/*
 * Basic s8 convolution function.
 *
 * Refer header file for details. Optimal use case for the DSP/MVE implementation is when input and output channels
 * are multiples of 4 or atleast greater than 4.
 *
 */

arm_cmsis_nn_status arm_convolve_s8(const cmsis_nn_context *ctx,
                                    const cmsis_nn_conv_params *conv_params,
                                    const cmsis_nn_per_channel_quant_params *quant_params,
                                    const cmsis_nn_dims *input_dims,
                                    const q7_t *input_data,
                                    const cmsis_nn_dims *filter_dims,
                                    const q7_t *filter_data,
                                    const cmsis_nn_dims *bias_dims,
                                    const int32_t *bias_data,
                                    const cmsis_nn_dims *output_dims,
                                    q7_t *output_data)
{
    (void)bias_dims;

    if (ctx->buf == NULL && arm_convolve_s8_get_buffer_size(input_dims, filter_dims) > 0)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    q15_t *buffer_a = (q15_t *)ctx->buf;

    const int32_t input_batches = input_dims->n;
    const uint16_t input_x = input_dims->w;
    const uint16_t input_y = input_dims->h;
    const uint16_t input_ch = input_dims->c;
    const uint16_t kernel_x = filter_dims->w;
    const uint16_t kernel_y = filter_dims->h;
    const uint16_t output_x = output_dims->w;
    const uint16_t output_y = output_dims->h;
    const uint16_t output_ch = output_dims->c;

    const uint16_t pad_x = conv_params->padding.w;
    const uint16_t pad_y = conv_params->padding.h;
    const uint16_t stride_x = conv_params->stride.w;
    const uint16_t stride_y = conv_params->stride.h;

    const int32_t input_offset = conv_params->input_offset;
    const int32_t out_offset = conv_params->output_offset;
    const int32_t out_activation_min = conv_params->activation.min;
    const int32_t out_activation_max = conv_params->activation.max;
    int32_t *output_mult = quant_params->multiplier;
    int32_t *output_shift = quant_params->shift;

    PROF_DECL(_conv_t0); /* arm_convolve_s8 전체 시작 */

    int i_batch;
    for (i_batch = 0; i_batch < input_batches; i_batch++)
    {
#if defined(ARM_MATH_MVEI)
        /* Generate upto four columns from the input tensor a GEMM computation */
        q7_t *im2col_buf = (q7_t *)buffer_a;
        q7_t *out = output_data;
        int32_t buffer_fill_cnt = 0;
        int32_t padded = 0;
        const int32_t num_elem = kernel_x * kernel_y * input_ch;
        const int32_t dilation_x = conv_params->dilation.w;
        const int32_t dilation_y = conv_params->dilation.h;

        /* This part implements the im2col function */
        for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
        {
            for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
            {
                const int32_t base_idx_x = stride_x * i_out_x - pad_x;
                const int32_t base_idx_y = stride_y * i_out_y - pad_y;

                for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                {
                    for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                    {
                        const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                        const int32_t k_x = base_idx_x + dilation_x * i_ker_x;

                        if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                        {
                            memset(im2col_buf, (int8_t)-input_offset, sizeof(q7_t) * input_ch);
                            padded = 1;
                        }
                        else
                        {
                            arm_memcpy_q7(im2col_buf, input_data + (k_y * input_x + k_x) * input_ch, input_ch);
                        }
                        im2col_buf += input_ch;
                    }
                }

                buffer_fill_cnt++;

                /* Computation is filed for every 4 columns */
                if (buffer_fill_cnt == 4 && (padded == 0))
                {
                    buffer_fill_cnt = 0;
                    out = arm_nn_mat_mul_core_4x_s8(num_elem,
                                                    num_elem,
                                                    (q7_t *)buffer_a,
                                                    filter_data,
                                                    output_ch,
                                                    conv_params,
                                                    quant_params,
                                                    bias_data,
                                                    out);
                    im2col_buf = (q7_t *)buffer_a;
                }
                else if (buffer_fill_cnt == 4 && (padded != 0))
                {
                    buffer_fill_cnt = 0;
                    out = arm_nn_mat_mult_s8(filter_data,
                                             (q7_t *)buffer_a,
                                             output_ch,
                                             4,
                                             output_shift,
                                             output_mult,
                                             out_offset,
                                             input_offset,
                                             0,
                                             out_activation_min,
                                             out_activation_max,
                                             num_elem,
                                             bias_data,
                                             out);

                    im2col_buf = (q7_t *)buffer_a;
                    padded = 0;
                }
            }
        }
        /* Handle left over columns */
        if (buffer_fill_cnt != 0)
        {
            out = arm_nn_mat_mult_s8(filter_data,
                                     (q7_t *)buffer_a,
                                     output_ch,
                                     buffer_fill_cnt,
                                     output_shift,
                                     output_mult,
                                     out_offset,
                                     input_offset,
                                     0,
                                     out_activation_min,
                                     out_activation_max,
                                     num_elem,
                                     bias_data,
                                     out);
        }
#else // #if defined(ARM_MATH_MVEI)
        const uint16_t dilation_x = conv_params->dilation.w;
        const uint16_t dilation_y = conv_params->dilation.h;

        int32_t i_out_y, i_out_x, i_ker_y, i_ker_x;

        /* Generate two columns from the input tensor a GEMM computation */
        q15_t *two_column_buf = buffer_a;
        q7_t *out = output_data;

        /* Zero-patch skip setup */
        const q7_t zero_val = (q7_t)(-input_offset);
        const int32_t col_size = input_ch * kernel_y * kernel_x;

        /* [실험] 필터 배치: packing(q15) 우선 → int8 SRAM → flash */
        const q7_t  *filter_src = filter_data;   /* int8 경로 (SRAM 또는 flash) */
        const q15_t *filter_q15 = 0;             /* packing 경로 */
        int use_packed = 0;
        const int32_t filter_elems = output_ch * col_size;
#if USE_PACKED_WEIGHT
        if ((int32_t)(filter_elems * (int)sizeof(q15_t)) <= (int32_t)sizeof(g_filter_sram))
        {
            q15_t *dst = (q15_t *)g_filter_sram;
            for (int _i = 0; _i < filter_elems; _i++)
                dst[_i] = (q15_t)filter_data[_i];   /* int8 → q15 부호확장 (weight zp=0) */
            filter_q15 = dst;
            use_packed = 1;
            g_packed_hits++;
        }
        else
#endif
#if USE_SRAM_FILTER
        if (filter_elems <= (int32_t)sizeof(g_filter_sram))
        {
            memcpy(g_filter_sram, filter_data, filter_elems);
            filter_src = g_filter_sram;
            g_filter_sram_hits++;
        }
#endif
        { /* else: flash 원본 사용 */ }

        /* Precompute bias-only output (result when all inputs = zero_val) */
        q7_t zero_patch_out[512];
        for (int oc = 0; oc < output_ch; oc++)
        {
            int32_t val = bias_data ? bias_data[oc] : 0;
            val = arm_nn_requantize(val, output_mult[oc], output_shift[oc]);
            val += out_offset;
            val = MAX(val, out_activation_min);
            val = MIN(val, out_activation_max);
            zero_patch_out[oc] = (q7_t)val;
        }

        int cols_zero = 0;

        /* This part implements the im2col function */
        for (i_out_y = 0; i_out_y < output_y; i_out_y++)
        {
            for (i_out_x = 0; i_out_x < output_x; i_out_x++)
            {
                const int32_t base_idx_y = stride_y * i_out_y - pad_y;
                const int32_t base_idx_x = stride_x * i_out_x - pad_x;

                /* Check if entire patch is zero_val */
                bool patch_zero = true;
                for (i_ker_y = 0; i_ker_y < kernel_y && patch_zero; i_ker_y++)
                {
                    for (i_ker_x = 0; i_ker_x < kernel_x && patch_zero; i_ker_x++)
                    {
                        const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                        const int32_t k_x = base_idx_x + dilation_x * i_ker_x;
                        if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                            continue;
                        const q7_t *px = input_data + (k_y * input_x + k_x) * input_ch;
                        for (int c = 0; c < input_ch; c++)
                        {
                            if (px[c] != zero_val) { patch_zero = false; break; }
                        }
                    }
                }

                PROF_INC(g_total_patches);
                if (patch_zero)
                {
                    memset(two_column_buf, 0, sizeof(q15_t) * col_size);
                    PROF_INC(g_skip_count);
                    cols_zero++;
                }
                else
                {
                    for (i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                    {
                        for (i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                        {
                            const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                            const int32_t k_x = base_idx_x + dilation_x * i_ker_x;
                            if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                            {
                                memset(two_column_buf, 0, sizeof(q15_t) * input_ch);
                            }
                            else
                            {
                                PROF_DECL(_ic_t0);
                                arm_q7_to_q15_with_offset(
                                    input_data + (k_y * input_x + k_x) * input_ch,
                                    two_column_buf, input_ch, input_offset);
                                PROF_ADD(g_imcol_cycles, _ic_t0);
                            }
                            two_column_buf += input_ch;
                        }
                    }
                    goto skip_advance;
                }
                two_column_buf += col_size;
                skip_advance:;

                /* Computation is fired for every 2 columns */
                if (two_column_buf == buffer_a + 2 * col_size)
                {
                    if (cols_zero == 2)
                    {
                        memcpy(out, zero_patch_out, output_ch);
                        out += output_ch;
                        memcpy(out, zero_patch_out, output_ch);
                        out += output_ch;
                    }
                    else
                    {
                        PROF_DECL(_mm_t0);
                        if (use_packed)
                            out = arm_nn_mat_mult_kernel_s16_packed(filter_q15,
                                                            buffer_a,
                                                            output_ch,
                                                            output_shift,
                                                            output_mult,
                                                            out_offset,
                                                            out_activation_min,
                                                            out_activation_max,
                                                            col_size,
                                                            bias_data,
                                                            out);
                        else
                            out = arm_nn_mat_mult_kernel_s8_s16(filter_src,
                                                            buffer_a,
                                                            output_ch,
                                                            output_shift,
                                                            output_mult,
                                                            out_offset,
                                                            out_activation_min,
                                                            out_activation_max,
                                                            col_size,
                                                            bias_data,
                                                            out);
                        PROF_ADD(g_mat_mult_cycles, _mm_t0);
                        PROF_INC(g_mat_mult_calls);
                    }
                    two_column_buf = buffer_a;
                    cols_zero = 0;
                }
            }
        }

        /* left-over because odd number of output pixels */
        if (two_column_buf != buffer_a)
        {
            const q7_t *ker_a = filter_src;
            int i;

            for (i = 0; i < output_ch; i++)
            {
                /* Load the accumulator with bias first */
                q31_t sum = 0;
                if (bias_data)
                {
                    sum = bias_data[i];
                }

                /* Point to the beginning of the im2col buffer where the input is available as a rearranged column */
                const q15_t *ip_as_col = buffer_a;

                /* 4 multiply and accumulates are done in one loop. */
#if defined(ARM_MATH_DSP)
                uint16_t col_count = (input_ch * kernel_y * kernel_x) >> 2;

                while (col_count)
                {
                    q31_t ker_a1, ker_a2;
                    q31_t ip_b1, ip_b2;

                    ker_a = read_and_pad(ker_a, &ker_a1, &ker_a2);

                    ip_b1 = arm_nn_read_q15x2_ia(&ip_as_col);
                    sum = __SMLAD(ker_a1, ip_b1, sum);
                    ip_b2 = arm_nn_read_q15x2_ia(&ip_as_col);
                    sum = __SMLAD(ker_a2, ip_b2, sum);

                    col_count--;
                }
                /* Handle left over mac */
                col_count = input_ch * kernel_y * kernel_x & 0x3;
#else
                uint16_t col_count = input_ch * kernel_y * kernel_x;
#endif
                while (col_count)
                {
                    q7_t ker_a1 = *ker_a++;
                    q15_t ip_b1 = *ip_as_col++;
                    sum += ker_a1 * ip_b1;
                    col_count--;
                }

                sum = arm_nn_requantize(sum, output_mult[i], output_shift[i]);
                sum += out_offset;
                sum = MAX(sum, out_activation_min);
                sum = MIN(sum, out_activation_max);
                *out++ = (q7_t)sum;
            }
        }
#endif // #if defined(ARM_MATH_MVEI)
        /* Advance to the next batch */
        input_data += (input_x * input_y * input_ch);
        output_data += (output_x * output_y * output_ch);
    }

    PROF_ADD(g_conv_total_cycles, _conv_t0);

    /* Return to application */
    return ARM_CMSIS_NN_SUCCESS;
}

int32_t arm_convolve_s8_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims)
{
#if defined(ARM_MATH_MVEI)
    int32_t col_length = input_dims->c * filter_dims->w * filter_dims->h;
    // Get number of complete int16 lanes(multiple of 8) for given col_length. This is dependent on
    // implementation of  arm_nn_mat_mult_s8
    col_length = (col_length + 7) / 8;
    // 4 -> number of im2col buffers, 8 -> 8 elements per Q register
    return 4 * col_length * 8 * (int32_t)sizeof(int8_t);
#else
    return (2 * input_dims->c * filter_dims->w * filter_dims->h) * (int32_t)sizeof(int16_t);
#endif
}

/**
 * @} end of NNConv group
 */
