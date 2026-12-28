# Work around ROCm 7.2 LLVM illegal register class in these two gfx1151 specializations.
foreach(width IN ITEMS 32 64)
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_${width}-ncols2_1.cu" PROPERTIES COMPILE_OPTIONS "-O0")
endforeach()
