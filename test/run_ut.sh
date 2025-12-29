#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
# ==============================================================================
set -e
script=$(readlink -f "$0")
route=$(dirname "$script")
rootdir=$(dirname "$route")
kia_dir=$(dirname "$rootdir")/automl_kia

if [ -e $kia_dir ]; then
    mkdir ${rootdir}/msmodelslim/pytorch/quant/ptq_tools/ptq_kia
    mkdir ${rootdir}/msmodelslim/onnx/squant_ptq/onnx_ptq_kia

    cp ${kia_dir}/quant_funcs.* ${rootdir}/msmodelslim/pytorch/quant/ptq_tools/ptq_kia -rf
    cp ${kia_dir}/weight_transform.* ${rootdir}/msmodelslim/pytorch/quant/ptq_tools/ptq_kia -rf

    cp ${kia_dir}/quant_funcs_onnx.* ${rootdir}/msmodelslim/onnx/squant_ptq/onnx_ptq_kia -rf
    cp ${kia_dir}/weight_transform_onnx.* ${rootdir}/msmodelslim/onnx/squant_ptq/onnx_ptq_kia -rf
fi

export PYTHONPATH="${rootdir}":$PYTHONPATH
export DEVICE_ID=0
echo "PYTHONPATH is ${PYTHONPATH}"

rm -rf ${route}/.coverage ${route}/report
mkdir -p ${route}/report
chmod o= ${route}/resources -R  # Others no permission
chmod g-w ${route}/resources -R  # Group not writable

ret=0
code_dir=${rootdir}/msmodelslim,${rootdir}/ascend_utils
cp ${rootdir}/lab_calib     ${rootdir}/msmodelslim/ -rf
cp ${rootdir}/lab_practice  ${rootdir}/msmodelslim/ -rf
cp ${rootdir}/config        ${rootdir}/msmodelslim/ -rf
# Final output results need a `final.xml`, but merging multi xml requires tools like  `junitparser`. Don't know how...
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/pytorch --junitxml="${route}/report/final.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/app --junitxml="${route}/report/final_app.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/core --junitxml="${route}/report/final_core.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/mindspore --junitxml="${route}/report/final_mindspore.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/common --junitxml="${route}/report/final_common.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/onnx --junitxml="${route}/report/final_onnx.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/processor --junitxml="${route}/report/final_processor.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/quant --junitxml="${route}/report/final_quant.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/utils --junitxml="${route}/report/final_utils.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/model --junitxml="${route}/report/final_model.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/smoke --junitxml="${route}/report/final_smoke.xml" || ret=1
python3 -m coverage run --branch --source=${code_dir} -p -m pytest ${route}/cases/infra --junitxml="${route}/report/final_infra.xml" || ret=1

python3 -m coverage combine
python3 -m coverage xml -o ${route}/report/coverage.xml
cat ${route}/report/coverage.xml | grep line-rate | grep coverage

# 函数名：check_coverage_threshold
# 功能：检查coverage.xml的行覆盖率是否达标，纯POSIX兼容，无bash独有语法
# 返回值：0=覆盖率达标/无异常  1=覆盖率不达标/文件不存在/数值提取失败
# 可改配置：函数内 coverage_threshold 直接修改阈值，无需改其他逻辑
check_coverage_threshold() {
    local coverage_xml="${route}/report/coverage.xml"
    local coverage_threshold="0.77"  # 目标覆盖率
    local line_rate truncated_rate int_part dec_part dec_part_truncated

    # 1. 检查覆盖率报告文件是否存在
    if [ ! -f "${coverage_xml}" ]; then
        echo -e "\nERROR: coverage.xml未生成，无法检查覆盖率"
        return 1
    fi

    # 2. 提取coverage.xml中的行覆盖率原始小数
    line_rate=$(cat "${coverage_xml}" | grep -P '<coverage\s+[^>]*line-rate="' | grep -oP 'line-rate="\K[0-9.]+')

    # 3. 纯文本截取保留小数点后2位，直接截断无四舍五入
    if echo "${line_rate}" | grep -q '\.'; then
        int_part=$(echo "${line_rate}" | cut -d '.' -f 1)          # 整数部分（0.7585→0）
        dec_part=$(echo "${line_rate}" | cut -d '.' -f 2)          # 小数部分（0.7585→7585）
        dec_part_truncated=$(echo "${dec_part}00" | cut -c 1-2)    # 补0后截取前2位（758500→75）
        truncated_rate="${int_part}.${dec_part_truncated}"
    else
        truncated_rate="${line_rate}.00"
    fi

    # 4. 校验提取的覆盖率数值格式有效性
    if ! echo "${truncated_rate}" | grep -q '^[0-9]\+\.[0-9]\{2\}$'; then
        echo -e "\nERROR: 无法提取有效语句覆盖率（原始值：${line_rate}）"
        return 1
    fi

    # 5. 覆盖率阈值校验
    if [ "${truncated_rate}" \< "${coverage_threshold}" ]; then
        echo -e "\nERROR: 语句覆盖率未达标（原始值：${line_rate} → 截取后：${truncated_rate} < ${coverage_threshold}）"
        return 1
    else
        echo -e "\nSUCCESS: 语句覆盖率达标（原始值：${line_rate} → 截取后：${truncated_rate} ≥ ${coverage_threshold}）"
        return 0
    fi
}

# 仅当 UT执行成功(ret=0) 时，才执行覆盖率校验；覆盖率失败则置ret=1
if [ ${ret} -eq 0 ]; then
    check_coverage_threshold || ret=1
fi

exit ${ret}