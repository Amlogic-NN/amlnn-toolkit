#
# Copyright (C) 2024–2025 Amlogic, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import sys
import os
from scipy import spatial
import numpy as np
import tensorflow as tf
import amlnn
from amlnn.api import AMLNN
amlnn =  AMLNN(log_level='DEBUG')

class aml_nn_model:
    def __init__(self):

        self.model_type='pt2' #[pt2/tflite]
        self.trunk_name ="cat_16"
        self.model_path='/xxxx/yolov8n.pt2'
        self.source_file='/xxxx/dataset.txt'
        self.normalization_mean = [[0.,0.,0.]]
        self.normalization_std =  [[255.0,255.0,255.0]]
        self.quantized_dtype="w4a16" #["w4a8","w4a16"]
        self.hybrid_ratio_all =np.round(np.linspace(0.1,0.5,2),2)
        self.groups=[32]
        self.iteration=32
        self.outdir='./'
        self.base_output_dir='./hybrid_aml_quant_out'
        self.input_npy_path=['yolov8n_trunc_nhwc.npy']
        self.output_npy_path=['yolov8n_trunc_nhwc_out_0.npy']
        #self.activation_quant_algo=["normal",'percentile',"histogram","omse"]
        self.activation_quant_algo=["normal",'percentile',"histogram","omse",'symm_hist_percentile', 'asymm_hist_percentile', 'asymm_hist_mse', 'symm_hist_mse', 'asymm_hist_kl', 'symm_hist_kl']
        self.w4a8_weight_quant_algo =["lsq","decoupleQ"]
        self.w4a16_weight_quant_algo =["lsq","decoupleQ","sinq"]
        self.inference_input_type="float32"
        self.inference_output_type="float32"

        self.percentile_sigma =[0.02,0.04,0.06,0.08,0.1,0.12,0.14,0.16,0.18,0.2]
        self.percentile_alpha =[0.9999,0.99999,0.999999,0.9999999]
        self.omse_range =[80,85,90,95,98]
        self.omse_step =[0.01,0.012,0.014,0.016,0.018,0.02]
        self.num_histogram_bins = [2048, 4096, 8192 , 12288,16384]
        #self.asymm_kl_start_ratio=[0.5,0.6,0.7,0.8,0.9]
        self.asymm_kl_start_ratio=[0.5,0.6]
        os.environ['AMLNN_ENABLE_CHANNEL_LAST_IO']=str(True)
        self.result="test_result.txt"
        self.output=[]
        self.euclidean_dis=[]
        self.cos_sim=[]

    def run_tflite(self):
        print("Load Model:{}".format(self.middle_tflite))
        interpreter = tf.lite.Interpreter(model_path=self.middle_tflite,num_threads=8)
        interpreter.allocate_tensors()

        for i in range(len(interpreter.get_input_details())):
            index = interpreter.get_input_details()[i]['index']
            name = interpreter.get_input_details()[i]["name"]
            shape = interpreter.get_input_details()[i]["shape"]
            dtype = interpreter.get_input_details()[i]["dtype"]
            quantization = interpreter.get_input_details()[i]["quantization"]
            print("\nInput[{}]: index:{},name:{} shape:{}, dtype:{}, quantization:{}".format(i, index, name, shape, dtype, quantization))

            data = np.load(self.input_npy_path[i])
            interpreter.set_tensor(index, data)

        interpreter.invoke()

        for i in range(len(interpreter.get_output_details())):
            index = interpreter.get_output_details()[i]['index']
            name = interpreter.get_output_details()[i]["name"]
            shape = interpreter.get_output_details()[i]["shape"]
            dtype = interpreter.get_output_details()[i]["dtype"]
            quantization = interpreter.get_output_details()[i]["quantization"]
            print("\nOutput[{}]: index:{}, shape:{}, dtype:{}, quantization:{}".format(i, index, name, shape, dtype, quantization))
            out = interpreter.get_tensor(index)
            self.output.append(out)
        #os.system("rm -rf {} ".format(self.middle_tflite))

    def compute_euclidean_dis_and_cos(self):
        if len(self.output) != len(self.output_npy_path):
            print("Error: The number of outputs does not match the number of outputs provided")
            exit()

        for i in range(len(self.output)):
            temp1=self.output[i]
            temp2=np.load(self.output_npy_path[i])

            squart_dis = tf.square(tf.subtract(temp1,temp2))
            dis_sum = tf.reduce_sum(squart_dis)
            euclidean = tf.sqrt(dis_sum)

            #cos_sim_temp = 1 - spatial.distance.cosine(temp1.reshape(1, -1), temp2.reshape(1, -1))
            cos_sim_temp = 1 - spatial.distance.cosine(temp1.reshape(-1), temp2.reshape(-1))
            self.euclidean_dis.append(float(euclidean.numpy()))
            self.cos_sim.append(cos_sim_temp)
            print("\n Result cos_sim:{},euclidean_dis:{}\n".format(self.cos_sim[-1], self.euclidean_dis[-1]))

    def record_result(self,cmd_line):
        with open(self.result, 'a') as record:
             record.write(cmd_line+" \n")
             for i in range(len(self.output)):
                 record.write("output[{}]:cosine similarity:{:-<8f},Euclidean distance:{:-<8f} \n".format(i, self.cos_sim[i], self.euclidean_dis[i]))
             record.write("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ \n")
        self.euclidean_dis=[]
        self.cos_sim=[]
        self.output=[]

    def test_result(self,cmd_line):
        self.run_tflite()

        self.compute_euclidean_dis_and_cos()

        self.record_result(cmd_line)

def main(argv):
    aml_model=aml_nn_model()
    if aml_model.model_type=="pt2":
        amlnn.load_pt2(aml_model.model_path,outputs=aml_model.trunk_name)
    elif aml_model.model_type=="tflite":
        amlnn.load_tflite(aml_model.model_path)
    elif aml_model.model_type=="pt":
        amlnn.load_pytorch(aml_model.model_path)
    elif aml_model.model_type=="onnx":
        amlnn.load_onnx(aml_model.model_path)
    file_prefix = "mobilenetv2"
    if aml_model.quantized_dtype=="w4a8":
        quantized_dtype="w4a8"
        for hybrid_ratio in aml_model.hybrid_ratio_all:
            for groups in aml_model.groups:
                for activation_quant_algo in aml_model.activation_quant_algo:
                    if activation_quant_algo=="percentile":
                        for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                            for percentile_sigma in aml_model.percentile_sigma:
                                for percentile_alpha in aml_model.percentile_alpha:
                                    dir_tag = (
                                        f"act_{activation_quant_algo}_"
                                        f"wt_{weight_quant_algo}_"
                                        f"{quantized_dtype}_"
                                        f"in_{aml_model.inference_input_type}_"
                                        f"out_{aml_model.inference_output_type}_"
                                        f"sigma{percentile_sigma}_alpha{percentile_alpha}"
                                        f"hybrid_ratio{hybrid_ratio}"
                                    )
                                    output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                    os.makedirs(output_dir, exist_ok=True)
                                    amlnn.config(normalization_mean=aml_model.normalization_mean,
                                                normalization_std=aml_model.normalization_std,
                                                quantized_dtype='w4a8',
                                                activation_quant_algo=activation_quant_algo,
                                                weight_quant_algo=weight_quant_algo,
                                                target_platform='PRODUCT_PID0XA003',
                                                export_intermediate=True,
                                                output_dir=output_dir,
                                                percentile_sigma=percentile_sigma,
                                                percentile_alpha=percentile_alpha,
                                                inference_input_type=aml_model.inference_input_type,
                                                inference_output_type=aml_model.inference_output_type,
                                                hybrid_ratio=hybrid_ratio,
                                                group_size=groups)
                                    amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.iteration)
                                    aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                    cmd_line=" -- activation_quant_algo {} --weight_quant_algo {} --percentile_sigma {} --percentile_alpha {} --hybrid_ratio {} --group_size {}".format(
                                    activation_quant_algo,weight_quant_algo,percentile_sigma,percentile_alpha,hybrid_ratio,groups)
                                    aml_model.test_result(cmd_line)
                    elif activation_quant_algo=="omse":
                        for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                            for omse_range in aml_model.omse_range:
                                for omse_steps in aml_model.omse_step:
                                    dir_tag = (
                                        f"act_{activation_quant_algo}_"
                                        f"wt_{weight_quant_algo}_"
                                        f"{quantized_dtype}_"
                                        f"in_{aml_model.inference_input_type}_"
                                        f"out_{aml_model.inference_output_type}_"
                                        f"omseRange{omse_range}_omseStep{omse_steps}"
                                        f"hybrid_ratio{hybrid_ratio}"
                                    )
                                    output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                    os.makedirs(output_dir, exist_ok=True)
                                    amlnn.config(normalization_mean=aml_model.normalization_mean,
                                                normalization_std=aml_model.normalization_std,
                                                quantized_dtype='w4a8',
                                                activation_quant_algo=activation_quant_algo,
                                                weight_quant_algo=weight_quant_algo,
                                                target_platform='PRODUCT_PID0XA003',
                                                export_intermediate=True,
                                                output_dir=output_dir,
                                                omse_range=omse_range,
                                                omse_steps=omse_steps,
                                                inference_input_type=aml_model.inference_input_type,
                                                inference_output_type=aml_model.inference_output_type,
                                                hybrid_ratio=hybrid_ratio,
                                                group_size=groups)
                                    amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.iteration)
                                    aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                    cmd_line=" -- activation_quant_algo {} --weight_quant_algo {} --omse_steps {} --omse_range {} --hybrid_ratio {} --group_size {} ".format(
                                    activation_quant_algo,weight_quant_algo,omse_steps,omse_range,hybrid_ratio,groups)
                                    aml_model.test_result(cmd_line)
                    elif activation_quant_algo=="histogram":
                        for histogram_bins in aml_model.num_histogram_bins:
                            for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                                dir_tag = (
                                    f"act_{activation_quant_algo}_"
                                    f"wt_{weight_quant_algo}_"
                                    f"{quantized_dtype}_"
                                    f"in_{aml_model.inference_input_type}_"
                                    f"out_{aml_model.inference_output_type}_"
                                    f"bins{histogram_bins}"
                                    f"hybrid_ratio{hybrid_ratio}"
                                )
                                output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                os.makedirs(output_dir, exist_ok=True)

                                amlnn.config(normalization_mean=aml_model.normalization_mean,
                                            normalization_std=aml_model.normalization_std,
                                            quantized_dtype='w4a8',
                                            activation_quant_algo=activation_quant_algo,
                                            weight_quant_algo=weight_quant_algo,
                                            target_platform='PRODUCT_PID0XA003',
                                            export_intermediate=True,
                                            output_dir=output_dir,
                                            histogram_bins=histogram_bins,
                                            inference_input_type=aml_model.inference_input_type,
                                            inference_output_type=aml_model.inference_output_type,
                                            hybrid_ratio=hybrid_ratio,
                                            group_size=groups)
                                amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.iteration)
                                aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                cmd_line=" -- activation_quant_algo {} --weight_quant_algo {} --histogram_bins {} --hybrid_ratio {} --group_size {} ".format(
                                activation_quant_algo,weight_quant_algo,histogram_bins,hybrid_ratio,groups)
                                aml_model.test_result(cmd_line)
                    elif activation_quant_algo=="normal":
                        for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                            dir_tag = (
                            f"act_{activation_quant_algo}_"
                            f"wt_{weight_quant_algo}_"
                            f"{quantized_dtype}_"
                            f"in_{aml_model.inference_input_type}_"
                            f"out_{aml_model.inference_output_type}"
                            f"hybrid_ratio{hybrid_ratio}"
                            )
                            output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                            os.makedirs(output_dir, exist_ok=True)
                            amlnn.config(normalization_mean=aml_model.normalization_mean,
                                        normalization_std=aml_model.normalization_std,
                                        quantized_dtype='w4a8',
                                        activation_quant_algo=activation_quant_algo,
                                        weight_quant_algo=weight_quant_algo,
                                        target_platform='PRODUCT_PID0XA003',
                                        export_intermediate=True,
                                        output_dir=aml_model.outdir,
                                        inference_input_type=aml_model.inference_input_type,
                                        inference_output_type=aml_model.inference_output_type,
                                        hybrid_ratio=hybrid_ratio,
                                        group_size=groups)
                            amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.iteration)
                            aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                            cmd_line=" -- activation_quant_algo {} --weight_quant_algo {} --hybrid_ratio {} --group_size {}  ".format(
                            activation_quant_algo,weight_quant_algo,hybrid_ratio,groups)
                            aml_model.test_result(cmd_line)


                    elif activation_quant_algo in ["symm_hist_percentile","asymm_hist_percentile"]:
                        for histogram_bins in aml_model.num_histogram_bins:
                            for percentile_alpha in aml_model.percentile_alpha:
                                for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                                    dir_tag = (
                                        f"act_{activation_quant_algo}_"
                                        f"wt_{weight_quant_algo}_"
                                        f"{quantized_dtype}_"
                                        f"in_{aml_model.inference_input_type}_"
                                        f"out_{aml_model.inference_output_type}_"
                                        f"bins{histogram_bins}_alpha{percentile_alpha}"
                                        f"hybrid_ratio{hybrid_ratio}"
                                    )
                                    output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                    os.makedirs(output_dir, exist_ok=True)
                                    amlnn.config(normalization_mean=aml_model.normalization_mean,
                                                normalization_std=aml_model.normalization_std,
                                                quantized_dtype='w4a8',
                                                activation_quant_algo=activation_quant_algo,
                                                weight_quant_algo=weight_quant_algo,
                                                target_platform='PRODUCT_PID0XA003',
                                                export_intermediate=True,
                                                output_dir=output_dir,
                                                percentile_alpha=percentile_alpha,
                                                histogram_bins=histogram_bins,
                                                inference_input_type=aml_model.inference_input_type,
                                                inference_output_type=aml_model.inference_output_type,
                                                hybrid_ratio=hybrid_ratio,
                                                group_size=groups)
                                    amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.itreation)
                                    aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                    cmd_line=" -- activation_quant_algo {} --histogram_bins {} --percentile_alpha {} --weight_quant_algo {} --hybrid_ratio {} --group_size {}".format(
                                        activation_quant_algo,histogram_bins,percentile_alpha,weight_quant_algo,hybrid_ratio,groups)
                                    aml_model.test_result(cmd_line)

                    elif activation_quant_algo in ["symm_hist_mse",'asymm_hist_mse']:
                        for histogram_bins in aml_model.num_histogram_bins:
                            for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                                dir_tag = (
                                    f"act_{activation_quant_algo}_"
                                    f"wt_{weight_quant_algo}_"
                                    f"{quantized_dtype}_"
                                    f"in_{aml_model.inference_input_type}_"
                                    f"out_{aml_model.inference_output_type}_"
                                    f"bins{histogram_bins}"
                                    f"hybrid_ratio{hybrid_ratio}"
                                )
                                output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                os.makedirs(output_dir, exist_ok=True)
                                amlnn.config(normalization_mean=aml_model.normalization_mean,
                                            normalization_std=aml_model.normalization_std,
                                            quantized_dtype=quantized_dtype,
                                            activation_quant_algo=activation_quant_algo,
                                            weight_quant_algo=weight_quant_algo,
                                            target_platform='PRODUCT_PID0XA003',
                                            export_intermediate=True,
                                            output_dir=output_dir,
                                            histogram_bins=histogram_bins,
                                            inference_input_type=aml_model.inference_input_type,
                                            inference_output_type=aml_model.inference_output_type,
                                            hybrid_ratio=hybrid_ratio,
                                            group_size=groups
                                            )
                                amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.itreation)
                                aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                cmd_line=" -- activation_quant_algo {} --histogram_bins {} --weight_quant_algo {} --hybrid_ratio {} --group_size {}".format(
                                    activation_quant_algo,histogram_bins,weight_quant_algo,hybrid_ratio,groups)
                                aml_model.test_result(cmd_line)

                    elif activation_quant_algo in ['asymm_hist_kl']:
                        for histogram_bins in aml_model.num_histogram_bins:
                            for asymm_kl_start_ratio in aml_model.asymm_kl_start_ratio:
                                for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                                    dir_tag = (
                                        f"act_{activation_quant_algo}_"
                                        f"wt_{weight_quant_algo}_"
                                        f"{quantized_dtype}_"
                                        f"in_{aml_model.inference_input_type}_"
                                        f"out_{aml_model.inference_output_type}_"
                                        f"bins{histogram_bins}_klratio{asymm_kl_start_ratio}"
                                        f"hybrid_ratio{hybrid_ratio}"
                                    )
                                    output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                    os.makedirs(output_dir, exist_ok=True)
                                    amlnn.config(normalization_mean=aml_model.normalization_mean,
                                                normalization_std=aml_model.normalization_std,
                                                quantized_dtype=quantized_dtype,
                                                activation_quant_algo=activation_quant_algo,
                                                weight_quant_algo=weight_quant_algo,
                                                target_platform='PRODUCT_PID0XA003',
                                                export_intermediate=True,
                                                output_dir=output_dir,
                                                asymm_kl_start_ratio=asymm_kl_start_ratio,
                                                histogram_bins=histogram_bins,
                                                inference_input_type=aml_model.inference_input_type,
                                                inference_output_type=aml_model.inference_output_type,
                                                hybrid_ratio=hybrid_ratio,
                                                group_size=groups
                                                )
                                    amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.itreation)
                                    aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                    cmd_line=" -- activation_quant_algo {} --histogram_bins {} --asymm_kl_start_ratio {} --weight_quant_algo {} --hybrid_ratio {} --group_size {}".format(
                                        activation_quant_algo,histogram_bins,asymm_kl_start_ratio,weight_quant_algo,hybrid_ratio,groups)
                                    aml_model.test_result(cmd_line)


                    elif activation_quant_algo in ['symm_hist_kl']:
                        for histogram_bins in aml_model.num_histogram_bins:
                            for weight_quant_algo in aml_model.w4a8_weight_quant_algo:
                                dir_tag = (
                                    f"act_{activation_quant_algo}_"
                                    f"wt_{weight_quant_algo}_"
                                    f"{quantized_dtype}_"
                                    f"in_{aml_model.inference_input_type}_"
                                    f"out_{aml_model.inference_output_type}_"
                                    f"bins{histogram_bins}"
                                )
                                output_dir = os.path.join(aml_model.base_output_dir, file_prefix,dir_tag)
                                os.makedirs(output_dir, exist_ok=True)
                                amlnn.config(normalization_mean=aml_model.normalization_mean,
                                            normalization_std=aml_model.normalization_std,
                                            quantized_dtype=quantized_dtype,
                                            activation_quant_algo=activation_quant_algo,
                                            weight_quant_algo=weight_quant_algo,
                                            target_platform='PRODUCT_PID0XA003',
                                            export_intermediate=True,
                                            output_dir=output_dir,
                                            histogram_bins=histogram_bins,
                                            inference_input_type=aml_model.inference_input_type,
                                            inference_output_type=aml_model.inference_output_type,
                                            hybrid_ratio=hybrid_ratio,
                                            group_size=groups)
                                amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.itreation)
                                aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                                cmd_line=" -- activation_quant_algo {} --histogram_bins {} --weight_quant_algo {} --hybrid_ratio {} --group_size {}".format(
                                    activation_quant_algo,histogram_bins,weight_quant_algo,hybrid_ratio,groups)
                                aml_model.test_result(cmd_line)


    elif  aml_model.quantized_dtype=="w4a16":
        for hybrid_ratio in aml_model.hybrid_ratio_all:
            for groups in aml_model.groups:
                for weight_quant_algo in aml_model.w4a16_weight_quant_algo:
                    amlnn.config(normalization_mean=aml_model.normalization_mean,
                                    normalization_std=aml_model.normalization_std,
                                    quantized_dtype='w4a16',
                                    weight_quant_algo=weight_quant_algo,
                                    target_platform='PRODUCT_PID0XA003',
                                    export_intermediate=True,
                                    output_dir=aml_model.outdir,
                                    inference_input_type=aml_model.inference_input_type,
                                    inference_output_type=aml_model.inference_output_type,
                                    hybrid_ratio=hybrid_ratio,
                                    group_size=groups)
                    amlnn.compile(dataset=aml_model.source_file, iterations=aml_model.iteration)
                    aml_model.middle_tflite=amlnn.base.params_config["model_ir_path"]
                    cmd_line=" -- weight_quant_algo {} --hybrid_ratio {} --group_size {}  ".format(
                    weight_quant_algo,hybrid_ratio,groups)
                    aml_model.test_result(cmd_line)

if __name__ == '__main__':
    main(sys.argv)
