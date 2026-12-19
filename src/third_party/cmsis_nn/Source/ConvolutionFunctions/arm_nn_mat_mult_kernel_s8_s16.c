/*
 * Copyright (C) 2010-2021 Arm Limited or its affiliates. All rights reserved.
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
 * Title:        arm_nn_mat_mult_kernel_s8_s16.c
 * Description:  Matrix-multiplication function for convolution
 *
 * $Date:        14. December 2021
 * $Revision:    V.1.1.0
 *
 * Target Processor:  Cortex-M cores
 * -------------------------------------------------------------------- */

#include "third_party/cmsis_nn/Include/arm_nnfunctions.h"
#include "third_party/cmsis_nn/Include/arm_nnsupportfunctions.h"

/*
 * Matrix-multiplication function for convolution with per-channel requantization.
 *
 * Refer header file for details.
 *
 */

q7_t *arm_nn_mat_mult_kernel_s8_s16(const q7_t *input_a,
                                    const q15_t *input_b,
                                    const uint16_t output_ch,
                                    const int32_t *out_shift,
                                    const int32_t *out_mult,
                                    const int32_t out_offset,
                                    const int16_t activation_min,
                                    const int16_t activation_max,
                                    const uint16_t num_col_a,
                                    const int32_t *const output_bias,
                                    q7_t *out_0)
{
#if !defined(ARM_MATH_MVEI)
    q7_t *out_1 = out_0 + output_ch;
    const int32_t *bias = output_bias;

    uint16_t row_count = output_ch / 2;
    const q7_t *ip_a0 = input_a;

    while (row_count)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;

        const q7_t *ip_a1 = ip_a0 + num_col_a;

        q31_t ch_0_out_0 = 0;
        q31_t ch_0_out_1 = 0;
        q31_t ch_1_out_0 = 0;
        q31_t ch_1_out_1 = 0;

        if (bias)
        {
            ch_0_out_0 = *bias;
            ch_0_out_1 = *bias++;
            ch_1_out_0 = *bias;
            ch_1_out_1 = *bias++;
        }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a / 4;

        while (col_count)
        {
            q31_t a01, a02, a11, a12;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);

            ip_a0 = read_and_pad(ip_a0, &a01, &a02);
            ip_a1 = read_and_pad(ip_a1, &a11, &a12);

            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
            ch_1_out_0 = __SMLAD(a11, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a11, b1, ch_1_out_1);

            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);

            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);
            ch_1_out_0 = __SMLAD(a12, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a12, b1, ch_1_out_1);

            col_count--;
        }

        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q7_t a0 = *ip_a0++;
            q15_t b0 = *ip_b0++;
            q7_t a1 = *ip_a1++;
            q15_t b1 = *ip_b1++;

            ch_0_out_0 += a0 * b0;
            ch_0_out_1 += a0 * b1;
            ch_1_out_0 += a1 * b0;
            ch_1_out_1 += a1 * b1;
            col_count--;
        }

        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;

        ch_0_out_1 = arm_nn_requantize(ch_0_out_1, *out_mult, *out_shift);
        ch_0_out_1 += out_offset;
        ch_0_out_1 = MAX(ch_0_out_1, activation_min);
        ch_0_out_1 = MIN(ch_0_out_1, activation_max);
        *out_1++ = (q7_t)ch_0_out_1;
        out_mult++;
        out_shift++;

        ch_1_out_0 = arm_nn_requantize(ch_1_out_0, *out_mult, *out_shift);
        ch_1_out_0 += out_offset;
        ch_1_out_0 = MAX(ch_1_out_0, activation_min);
        ch_1_out_0 = MIN(ch_1_out_0, activation_max);
        *out_0++ = (q7_t)ch_1_out_0;

        ch_1_out_1 = arm_nn_requantize(ch_1_out_1, *out_mult, *out_shift);
        ch_1_out_1 += out_offset;
        ch_1_out_1 = MAX(ch_1_out_1, activation_min);
        ch_1_out_1 = MIN(ch_1_out_1, activation_max);
        *out_1++ = (q7_t)ch_1_out_1;
        out_mult++;
        out_shift++;

        ip_a0 += num_col_a;
        row_count--;
    }

    if (output_ch & 0x1)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;

        q31_t ch_0_out_0 = 0;
        q31_t ch_0_out_1 = 0;

        if (bias)
        {
            ch_0_out_0 = *bias;
            ch_0_out_1 = *bias++;
        }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a >> 2;

        while (col_count)
        {
            q31_t a01, a02;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);

            ip_a0 = read_and_pad(ip_a0, &a01, &a02);

            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);

            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);

            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);

            col_count--;
        }

        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q7_t a0 = *ip_a0++;
            q15_t b0 = *ip_b0++;
            q15_t b1 = *ip_b1++;

            ch_0_out_0 += a0 * b0;
            ch_0_out_1 += a0 * b1;
            col_count--;
        }

        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;

        ch_0_out_1 = arm_nn_requantize(ch_0_out_1, *out_mult, *out_shift);
        ch_0_out_1 += out_offset;
        ch_0_out_1 = MAX(ch_0_out_1, activation_min);
        ch_0_out_1 = MIN(ch_0_out_1, activation_max);
        *out_1++ = (q7_t)ch_0_out_1;
        out_mult++;
        out_shift++;
    }

    out_0 += output_ch;
    return out_0;
#else
    (void)input_a;
    (void)input_b;
    (void)output_ch;
    (void)out_shift;
    (void)out_mult;
    (void)out_offset;
    (void)activation_min;
    (void)activation_max;
    (void)num_col_a;
    (void)output_bias;
    (void)out_0;
    return NULL;
#endif
}

/*
 * Packed-weight variant: input_a (filter) is pre-expanded to q15.
 * Inner loop reads filter via read_q15x2 directly → removes per-call
 * read_and_pad (__SXTB16/__PKH) unpacking. input_b (im2col) unchanged.
 */
q7_t *arm_nn_mat_mult_kernel_s16_packed(const q15_t *input_a,
                                        const q15_t *input_b,
                                        const uint16_t output_ch,
                                        const int32_t *out_shift,
                                        const int32_t *out_mult,
                                        const int32_t out_offset,
                                        const int16_t activation_min,
                                        const int16_t activation_max,
                                        const uint16_t num_col_a,
                                        const int32_t *const output_bias,
                                        q7_t *out_0)
{
#if !defined(ARM_MATH_MVEI)
    q7_t *out_1 = out_0 + output_ch;
    const int32_t *bias = output_bias;
    uint16_t row_count = output_ch / 2;
    const q15_t *ip_a0 = input_a;

    while (row_count)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;
        const q15_t *ip_a1 = ip_a0 + num_col_a;

        q31_t ch_0_out_0 = 0, ch_0_out_1 = 0, ch_1_out_0 = 0, ch_1_out_1 = 0;
        if (bias)
        {
            ch_0_out_0 = *bias; ch_0_out_1 = *bias++;
            ch_1_out_0 = *bias; ch_1_out_1 = *bias++;
        }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a / 4;
        while (col_count)
        {
            q31_t a01, a02, a11, a12;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);

            a01 = arm_nn_read_q15x2_ia(&ip_a0);   /* [w0,w1] — read_and_pad 대체 */
            a02 = arm_nn_read_q15x2_ia(&ip_a0);   /* [w2,w3] */
            a11 = arm_nn_read_q15x2_ia(&ip_a1);
            a12 = arm_nn_read_q15x2_ia(&ip_a1);

            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
            ch_1_out_0 = __SMLAD(a11, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a11, b1, ch_1_out_1);

            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);

            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);
            ch_1_out_0 = __SMLAD(a12, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a12, b1, ch_1_out_1);

            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q15_t a0 = *ip_a0++;
            q15_t b0 = *ip_b0++;
            q15_t a1 = *ip_a1++;
            q15_t b1 = *ip_b1++;
            ch_0_out_0 += a0 * b0;
            ch_0_out_1 += a0 * b1;
            ch_1_out_0 += a1 * b0;
            ch_1_out_1 += a1 * b1;
            col_count--;
        }

        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;

        ch_0_out_1 = arm_nn_requantize(ch_0_out_1, *out_mult, *out_shift);
        ch_0_out_1 += out_offset;
        ch_0_out_1 = MAX(ch_0_out_1, activation_min);
        ch_0_out_1 = MIN(ch_0_out_1, activation_max);
        *out_1++ = (q7_t)ch_0_out_1;
        out_mult++; out_shift++;

        ch_1_out_0 = arm_nn_requantize(ch_1_out_0, *out_mult, *out_shift);
        ch_1_out_0 += out_offset;
        ch_1_out_0 = MAX(ch_1_out_0, activation_min);
        ch_1_out_0 = MIN(ch_1_out_0, activation_max);
        *out_0++ = (q7_t)ch_1_out_0;

        ch_1_out_1 = arm_nn_requantize(ch_1_out_1, *out_mult, *out_shift);
        ch_1_out_1 += out_offset;
        ch_1_out_1 = MAX(ch_1_out_1, activation_min);
        ch_1_out_1 = MIN(ch_1_out_1, activation_max);
        *out_1++ = (q7_t)ch_1_out_1;
        out_mult++; out_shift++;

        ip_a0 += num_col_a;
        row_count--;
    }

    if (output_ch & 0x1)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;
        q31_t ch_0_out_0 = 0, ch_0_out_1 = 0;
        if (bias) { ch_0_out_0 = *bias; ch_0_out_1 = *bias++; }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a >> 2;
        while (col_count)
        {
            q31_t a01, a02;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);
            a01 = arm_nn_read_q15x2_ia(&ip_a0);
            a02 = arm_nn_read_q15x2_ia(&ip_a0);
            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);
            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);
            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q15_t a0 = *ip_a0++;
            q15_t b0 = *ip_b0++;
            q15_t b1 = *ip_b1++;
            ch_0_out_0 += a0 * b0;
            ch_0_out_1 += a0 * b1;
            col_count--;
        }

        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;

        ch_0_out_1 = arm_nn_requantize(ch_0_out_1, *out_mult, *out_shift);
        ch_0_out_1 += out_offset;
        ch_0_out_1 = MAX(ch_0_out_1, activation_min);
        ch_0_out_1 = MIN(ch_0_out_1, activation_max);
        *out_1++ = (q7_t)ch_0_out_1;
        out_mult++; out_shift++;
    }

    out_0 += output_ch;
    return out_0;
#else
    (void)input_a; (void)input_b; (void)output_ch; (void)out_shift;
    (void)out_mult; (void)out_offset; (void)activation_min; (void)activation_max;
    (void)num_col_a; (void)output_bias; (void)out_0;
    return NULL;
#endif
}

/*
 * 1-column variant: processes 1 output position per call.
 * Used when one column in a 2-col pair is all-zero (zero-skip mixed case).
 */
q7_t *arm_nn_mat_mult_kernel_s8_s16_1col(const q7_t *input_a,
                                          const q15_t *input_b,
                                          const uint16_t output_ch,
                                          const int32_t *out_shift,
                                          const int32_t *out_mult,
                                          const int32_t out_offset,
                                          const int16_t activation_min,
                                          const int16_t activation_max,
                                          const uint16_t num_col_a,
                                          const int32_t *const output_bias,
                                          q7_t *out_0)
{
#if !defined(ARM_MATH_MVEI)
    const int32_t *bias = output_bias;
    uint16_t row_count = output_ch / 2;
    const q7_t *ip_a0 = input_a;

    while (row_count)
    {
        const q15_t *ip_b0 = input_b;
        const q7_t  *ip_a1 = ip_a0 + num_col_a;

        q31_t ch_0_out_0 = 0;
        q31_t ch_1_out_0 = 0;

        if (bias)
        {
            ch_0_out_0 = *bias++;
            ch_1_out_0 = *bias++;
        }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a / 4;
        while (col_count)
        {
            q31_t a01, a02, a11, a12;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);

            ip_a0 = read_and_pad(ip_a0, &a01, &a02);
            ip_a1 = read_and_pad(ip_a1, &a11, &a12);

            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_1_out_0 = __SMLAD(a11, b0, ch_1_out_0);

            b0 = arm_nn_read_q15x2_ia(&ip_b0);

            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_1_out_0 = __SMLAD(a12, b0, ch_1_out_0);

            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q7_t  a0 = *ip_a0++, a1 = *ip_a1++;
            q15_t b0 = *ip_b0++;
            ch_0_out_0 += a0 * b0;
            ch_1_out_0 += a1 * b0;
            col_count--;
        }

        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;

        ch_1_out_0 = arm_nn_requantize(ch_1_out_0, *out_mult, *out_shift);
        ch_1_out_0 += out_offset;
        ch_1_out_0 = MAX(ch_1_out_0, activation_min);
        ch_1_out_0 = MIN(ch_1_out_0, activation_max);
        *out_0++ = (q7_t)ch_1_out_0;
        out_mult++;
        out_shift++;

        ip_a0 += num_col_a;
        row_count--;
    }

    if (output_ch & 0x1)
    {
        const q15_t *ip_b0 = input_b;
        q31_t ch_0_out_0 = 0;
        if (bias) { ch_0_out_0 = *bias++; }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a >> 2;
        while (col_count)
        {
            q31_t a01, a02;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            ip_a0 = read_and_pad(ip_a0, &a01, &a02);
            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            ch_0_out_0 += *ip_a0++ * *ip_b0++;
            col_count--;
        }
        ch_0_out_0 = arm_nn_requantize(ch_0_out_0, *out_mult, *out_shift);
        ch_0_out_0 += out_offset;
        ch_0_out_0 = MAX(ch_0_out_0, activation_min);
        ch_0_out_0 = MIN(ch_0_out_0, activation_max);
        *out_0++ = (q7_t)ch_0_out_0;
        out_mult++;
        out_shift++;
    }

    return out_0;
#else
    (void)input_a; (void)input_b; (void)output_ch; (void)out_shift;
    (void)out_mult; (void)out_offset; (void)activation_min; (void)activation_max;
    (void)num_col_a; (void)output_bias; (void)out_0;
    return NULL;
#endif
}

// 4-col kernel removed (register spilling on Cortex-M4)

#if 0
q7_t *arm_nn_mat_mult_kernel_s8_s16_4col(const q7_t *input_a,
                                          const q15_t *input_b,
                                          const uint16_t output_ch,
                                          const int32_t *out_shift,
                                          const int32_t *out_mult,
                                          const int32_t out_offset,
                                          const int16_t activation_min,
                                          const int16_t activation_max,
                                          const uint16_t num_col_a,
                                          const int32_t *const output_bias,
                                          q7_t *out_0)
{
#if !defined(ARM_MATH_MVEI)
    q7_t *out_1 = out_0 + output_ch;
    q7_t *out_2 = out_1 + output_ch;
    q7_t *out_3 = out_2 + output_ch;
    const int32_t *bias = output_bias;

    uint16_t row_count = output_ch / 2;
    const q7_t *ip_a0 = input_a;

    while (row_count)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;
        const q15_t *ip_b2 = ip_b1 + num_col_a;
        const q15_t *ip_b3 = ip_b2 + num_col_a;

        const q7_t *ip_a1 = ip_a0 + num_col_a;

        q31_t ch_0_out_0 = 0, ch_0_out_1 = 0, ch_0_out_2 = 0, ch_0_out_3 = 0;
        q31_t ch_1_out_0 = 0, ch_1_out_1 = 0, ch_1_out_2 = 0, ch_1_out_3 = 0;

        if (bias)
        {
            ch_0_out_0 = ch_0_out_1 = ch_0_out_2 = ch_0_out_3 = *bias++;
            ch_1_out_0 = ch_1_out_1 = ch_1_out_2 = ch_1_out_3 = *bias++;
        }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a / 4;
        while (col_count)
        {
            q31_t a01, a02, a11, a12;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);
            q31_t b2 = arm_nn_read_q15x2_ia(&ip_b2);
            q31_t b3 = arm_nn_read_q15x2_ia(&ip_b3);

            ip_a0 = read_and_pad(ip_a0, &a01, &a02);
            ip_a1 = read_and_pad(ip_a1, &a11, &a12);

            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
            ch_0_out_2 = __SMLAD(a01, b2, ch_0_out_2);
            ch_0_out_3 = __SMLAD(a01, b3, ch_0_out_3);
            ch_1_out_0 = __SMLAD(a11, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a11, b1, ch_1_out_1);
            ch_1_out_2 = __SMLAD(a11, b2, ch_1_out_2);
            ch_1_out_3 = __SMLAD(a11, b3, ch_1_out_3);

            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);
            b2 = arm_nn_read_q15x2_ia(&ip_b2);
            b3 = arm_nn_read_q15x2_ia(&ip_b3);

            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);
            ch_0_out_2 = __SMLAD(a02, b2, ch_0_out_2);
            ch_0_out_3 = __SMLAD(a02, b3, ch_0_out_3);
            ch_1_out_0 = __SMLAD(a12, b0, ch_1_out_0);
            ch_1_out_1 = __SMLAD(a12, b1, ch_1_out_1);
            ch_1_out_2 = __SMLAD(a12, b2, ch_1_out_2);
            ch_1_out_3 = __SMLAD(a12, b3, ch_1_out_3);

            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q7_t  a0 = *ip_a0++, a1 = *ip_a1++;
            q15_t b0 = *ip_b0++, b1 = *ip_b1++, b2 = *ip_b2++, b3 = *ip_b3++;
            ch_0_out_0 += a0 * b0; ch_0_out_1 += a0 * b1;
            ch_0_out_2 += a0 * b2; ch_0_out_3 += a0 * b3;
            ch_1_out_0 += a1 * b0; ch_1_out_1 += a1 * b1;
            ch_1_out_2 += a1 * b2; ch_1_out_3 += a1 * b3;
            col_count--;
        }

#define STORE_4(acc0, acc1, acc2, acc3)                                     \
        acc0 = arm_nn_requantize(acc0, *out_mult, *out_shift);              \
        acc0 += out_offset;                                                 \
        acc0 = MAX(acc0, activation_min); acc0 = MIN(acc0, activation_max); \
        *out_0++ = (q7_t)acc0;                                             \
        acc1 = arm_nn_requantize(acc1, *out_mult, *out_shift);              \
        acc1 += out_offset;                                                 \
        acc1 = MAX(acc1, activation_min); acc1 = MIN(acc1, activation_max); \
        *out_1++ = (q7_t)acc1;                                             \
        acc2 = arm_nn_requantize(acc2, *out_mult, *out_shift);              \
        acc2 += out_offset;                                                 \
        acc2 = MAX(acc2, activation_min); acc2 = MIN(acc2, activation_max); \
        *out_2++ = (q7_t)acc2;                                             \
        acc3 = arm_nn_requantize(acc3, *out_mult, *out_shift);              \
        acc3 += out_offset;                                                 \
        acc3 = MAX(acc3, activation_min); acc3 = MIN(acc3, activation_max); \
        *out_3++ = (q7_t)acc3;                                             \
        out_mult++; out_shift++;

        STORE_4(ch_0_out_0, ch_0_out_1, ch_0_out_2, ch_0_out_3)
        STORE_4(ch_1_out_0, ch_1_out_1, ch_1_out_2, ch_1_out_3)
#undef STORE_4

        ip_a0 += num_col_a;
        row_count--;
    }

    /* odd output_ch leftover: 1-row × 4-col */
    if (output_ch & 0x1)
    {
        const q15_t *ip_b0 = input_b;
        const q15_t *ip_b1 = ip_b0 + num_col_a;
        const q15_t *ip_b2 = ip_b1 + num_col_a;
        const q15_t *ip_b3 = ip_b2 + num_col_a;

        q31_t ch_0_out_0 = 0, ch_0_out_1 = 0, ch_0_out_2 = 0, ch_0_out_3 = 0;
        if (bias) { ch_0_out_0 = ch_0_out_1 = ch_0_out_2 = ch_0_out_3 = *bias++; }

#if defined(ARM_MATH_DSP)
        uint16_t col_count = num_col_a >> 2;
        while (col_count)
        {
            q31_t a01, a02;
            q31_t b0 = arm_nn_read_q15x2_ia(&ip_b0);
            q31_t b1 = arm_nn_read_q15x2_ia(&ip_b1);
            q31_t b2 = arm_nn_read_q15x2_ia(&ip_b2);
            q31_t b3 = arm_nn_read_q15x2_ia(&ip_b3);
            ip_a0 = read_and_pad(ip_a0, &a01, &a02);
            ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
            ch_0_out_2 = __SMLAD(a01, b2, ch_0_out_2);
            ch_0_out_3 = __SMLAD(a01, b3, ch_0_out_3);
            b0 = arm_nn_read_q15x2_ia(&ip_b0);
            b1 = arm_nn_read_q15x2_ia(&ip_b1);
            b2 = arm_nn_read_q15x2_ia(&ip_b2);
            b3 = arm_nn_read_q15x2_ia(&ip_b3);
            ch_0_out_0 = __SMLAD(a02, b0, ch_0_out_0);
            ch_0_out_1 = __SMLAD(a02, b1, ch_0_out_1);
            ch_0_out_2 = __SMLAD(a02, b2, ch_0_out_2);
            ch_0_out_3 = __SMLAD(a02, b3, ch_0_out_3);
            col_count--;
        }
        col_count = num_col_a & 0x3;
#else
        uint16_t col_count = num_col_a;
#endif
        while (col_count)
        {
            q7_t  a0 = *ip_a0++;
            q15_t b0 = *ip_b0++, b1 = *ip_b1++, b2 = *ip_b2++, b3 = *ip_b3++;
            ch_0_out_0 += a0 * b0; ch_0_out_1 += a0 * b1;
            ch_0_out_2 += a0 * b2; ch_0_out_3 += a0 * b3;
            col_count--;
        }

#define STORE_1x4(acc, out_ptr)                                             \
        acc = arm_nn_requantize(acc, *out_mult, *out_shift);                \
        acc += out_offset;                                                  \
        acc = MAX(acc, activation_min); acc = MIN(acc, activation_max);     \
        *out_ptr++ = (q7_t)acc;

        STORE_1x4(ch_0_out_0, out_0)
        STORE_1x4(ch_0_out_1, out_1)
        STORE_1x4(ch_0_out_2, out_2)
        STORE_1x4(ch_0_out_3, out_3)
#undef STORE_1x4
        out_mult++; out_shift++;
    }

    out_0 += 3 * output_ch;
    return out_0;
#else
    (void)input_a; (void)input_b; (void)output_ch; (void)out_shift;
    (void)out_mult; (void)out_offset; (void)activation_min; (void)activation_max;
    (void)num_col_a; (void)output_bias; (void)out_0;
    return NULL;
#endif
}
#endif /* 4-col disabled */
