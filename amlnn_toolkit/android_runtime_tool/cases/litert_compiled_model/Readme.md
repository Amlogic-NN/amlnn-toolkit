CompiledModel API case

Version confirm:
NNSDK Version: v3.0.4, 2026.11
NNSDK2 Version: v1.2.0, 2026.11
Compiler_adla Version: v3.6.0
ADLA Version: 2.12.251.1

- Push the existing amlogic_CompiledModel_benchmark and its required prebuilt libraries to an executable directory on the device (for example /data/local/tmp/ or your designated working directory), and make sure they are executable:
  - First, adb push the files to the target directory
  - Then, on the device, run chmod +x <binary>
- Run command:

```bash
export LD_LIBRARY_PATH=:$(pwd)
./amlogic_CompiledModel_benchmark mobilenet_v2_1.0_224_quant.tflite
```

- Example output:

```bash
INFO: [aml_delegate_kernel.cc:499] [BuildGraph] AmlContextCompile done path=/data/vendor/nn/mobilenet_v2_1.0_224_quant_u8.adla cache_hit=0
INFO: [aml_delegate_kernel.cc:118] [AmlDelegateKernel] NNSDK1 Model Create path=/data/vendor/nn/mobilenet_v2_1.0_224_quant_u8.adla
global_dependency_mode 2
Compiler Config:
  Compiler Version: 3.6.0
  Target Version  : r4p0
  Branch          : r3.6.x
  Commit          : 564b0d00
  AXI SRAM Size   : 245760
  Precise Mode    : true
  Disable Fusion  : false
 [adla_platform_open:250]LIBADLA, 2.12.251.1

The minimum amount of memory needed for initializing the context is:
        model alloc from os          0x00000000,( 0.00 MByte)
        model alloc from drv         0x003179c0,( 3.09 MByte)
        model addition alloc from os 0x0001f5c8,( 0.12 MByte)
sys mem_available 5945028 KB (5805.69 MB)
Evaluate the smmu_tlb_type is 0
memory usage:
        model alloc from os          0x00000000,( 0.00 MByte)
        model alloc from drv         0x003179c0,( 3.09 MByte)
        model addition alloc from os  0x000286a8,( 0.16 MByte)
5.AML_Delegate AllocateTensors
6.AML_Delegate set input
6.AML_Delegate Start to do invoke
Inference status: 0
Output tensor 0
Output tensor name: output
Output tensor type: 3
Output tensor size (bytes): 1001
Output tensor dims: 1 1001
-------------- finished -------------
```
