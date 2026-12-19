#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"   
#include "test_data.h"    
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/micro_time.h"

extern "C" {
  extern volatile uint32_t g_mat_mult_cycles;
  extern volatile uint32_t g_mat_mult_calls;
  extern volatile uint32_t g_imcol_cycles;
  extern volatile uint32_t g_conv_total_cycles;
  extern volatile uint32_t g_mean_cycles;
  extern volatile uint32_t g_mean_calls;
  extern volatile uint32_t g_fc_cycles;
  extern volatile uint32_t g_fc_calls;
  extern volatile uint32_t g_quant_cycles;
  extern volatile uint32_t g_quant_calls;
  extern volatile uint32_t g_skip_count;
  extern volatile uint32_t g_total_patches;
}

namespace {
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor *input = nullptr, *output = nullptr;
  constexpr int kArenaSize = 16 * 1024;          
  alignas(16) uint8_t tensor_arena[kArenaSize];
}

void setup() {
  Serial.begin(115200);
  while (!Serial);
  
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;

  tflite::InitializeTarget();

  const tflite::Model* model = tflite::GetModel(proj_mnist_tflite);
  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddQuantize();
  resolver.AddConv2D();
  resolver.AddMean();
  resolver.AddFullyConnected();

  static tflite::MicroProfiler profiler;                      
  static tflite::MicroInterpreter ti(model, resolver,
       tensor_arena, kArenaSize, nullptr, &profiler);          
  interpreter = &ti;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors FAILED"); return;
  }
  input  = interpreter->input(0);
  output = interpreter->output(0);

  Serial.print("ticks_per_second = ");
  Serial.println(tflite::ticks_per_second());   // 1000000 이면 1tick=1us

  // ===== 정확도 =====
  int correct = 0;
  for (int i = 0; i < kNumTest; i++) {
    for (int p = 0; p < 784; p++) input->data.uint8[p] = test_images[i][p];
    profiler.ClearEvents();          // 정확도 루프에선 이벤트 안 쌓이게 비움
    interpreter->Invoke();
    int pred = 0; uint8_t best = 0;
    for (int c = 0; c < 10; c++)
      if (output->data.uint8[c] > best) { best = output->data.uint8[c]; pred = c; }
    if (pred == test_labels[i]) correct++;
  }
  Serial.print("Accuracy: "); Serial.println((float)correct / kNumTest, 4);

  // ===== 워밍업 =====
  for (int p = 0; p < 784; p++) input->data.uint8[p] = test_images[0][p];
  interpreter->Invoke();

  g_mat_mult_cycles  = 0;
  g_mat_mult_calls   = 0;
  g_imcol_cycles    = 0;
  g_conv_total_cycles = 0;
  g_mean_cycles = g_mean_calls = 0;
  g_fc_cycles   = g_fc_calls   = 0;
  g_quant_cycles = g_quant_calls = 0;
  g_imcol_cycles = 0;
  
  // ===== layer별 + 전체 (profiler) =====
  profiler.ClearEvents();
  interpreter->Invoke();             // 1회 분해
  Serial.println("---- per-layer (us) ----");
  profiler.LogCsv();                 // Event,Tag,Ticks  ← layer별 각각
  Serial.print("TOTAL (us): ");
  Serial.println(profiler.GetTotalTicks());   // ← 전체
  Serial.println("---- per-op-type sum ----");
  profiler.LogTicksPerTagCsv();      // op종류별 합산(보너스)

  //함수 수준
  Serial.print("arm_convolve_s8  총계 (us): ");
  Serial.println(g_conv_total_cycles / 64);
  Serial.print("arm_nn_mat_mult  총계 (us): ");
  Serial.println(g_mat_mult_cycles / 64);
  Serial.print("im2col           총계 (us): ");
  Serial.println(g_imcol_cycles / 64);
  Serial.print("mat_mult 비율 (%): ");
  Serial.println(g_conv_total_cycles ? (g_mat_mult_cycles * 100 / g_conv_total_cycles) : 0);
  Serial.print("mat_mult 호출 횟수: ");
  Serial.println(g_mat_mult_calls);
  Serial.print("MEAN 총계 (us): ");   Serial.println(g_mean_cycles / 64);
  Serial.print("MEAN 호출 횟수: ");   Serial.println(g_mean_calls);
  Serial.print("FC 총계 (us): ");     Serial.println(g_fc_cycles / 64);
  Serial.print("FC 호출 횟수: ");     Serial.println(g_fc_calls);
  Serial.print("QUANTIZE 총계 (us): "); Serial.println(g_quant_cycles / 64);
  Serial.print("QUANTIZE 호출 횟수: "); Serial.println(g_quant_calls);
  Serial.print("skip: "); Serial.print(g_skip_count);
  Serial.print(" / "); Serial.print(g_total_patches);
  Serial.print(" (");
  Serial.print(100.0f * g_skip_count / g_total_patches);
  Serial.println("%)");

  // ===== 100장 (0~9 클래스 각 10장) 측정 =====
  uint32_t t_total = 0;
  uint32_t t_per_class[10] = {0};

  for (int i = 0; i < kNumTest; i++) {
    for (int p = 0; p < 784; p++) input->data.uint8[p] = test_images[i][p];
    uint32_t t0 = micros();
    interpreter->Invoke();
    uint32_t t1 = micros();
    uint32_t dt = t1 - t0;
    t_total += dt;
    t_per_class[test_labels[i]] += dt;
  }

  Serial.print("Avg over 100 imgs (ms): ");
  Serial.println(t_total / 100.0f / 1000.0f, 3);

  Serial.println("Per-class avg (ms):");
  for (int c = 0; c < 10; c++) {
    Serial.print("  class "); Serial.print(c); Serial.print(": ");
    Serial.println(t_per_class[c] / 10.0f / 1000.0f, 3);
  }
 
  Serial.print("Arena used (bytes): ");
  Serial.println(interpreter->arena_used_bytes());

}

void loop() {}
