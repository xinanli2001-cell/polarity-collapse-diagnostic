APIN-D-26-13472  |  本地补充实验

先看 RUN_MANIFEST.json 的更新时间、已完成训练数和缺失文件。训练日志为 training.log。
各 JSON 只汇总种子齐全的组。partial 表示仍有配置缺失，另看 local_status 区分本地与 API 覆盖。
没有发起付费请求。历史缓存的文件名无法证明服务端实际返回的模型版本。

E1  主探针的概率偏移与复训标签。changed_labels_vs_archived_out_of_553 记录逐种子差异。
E2  五套冻结泛化探针。neg/pos 按事实极性分层，delta_pi_neg/pos 按线索极性分层。
E3  10 个配对种子。差值按名称左减右。Wilcoxon 为未调整双侧检验，原四项准确性检验另报 Holm。
    test.csv 有 123 条方面记录、115 个不同 ID。配对 t 区间只覆盖种子变异。
    条件资格按裸句预测正确计数。任一极性没有合格事实时，条件宏平均留空。
E4  一致方面标注作为句子极性代理。XML 中含 conflict 方面的 45 句已排除。
    原始 CSV 文本保持不变。词典反向线索不等同于人工确认的语用冲突，VADER 与筛选共用词典。
    147 句有反向强词，其中 39 句在前五词内命中。另报全部 2323 句对照及域、极性相同、长度最近的 147 句对照。
    匹配前不看预测。对照的反极性预测单独命名为 opposite。所有比较均为观察性比较。
E5  两位标注员整体情感一致的子集为讽刺 77 条、混合 81 条。按唯一 ID 对齐。
    一条讽刺记录在一份标注表中少一个撇号，保留原语料文本。三类 macro-F1 对零分母记零。
    混合子集只有 3 条正向金标。逐条重抽样未处理共享子句或成对顺序造成的依赖。

统计使用 10000 次重抽样、种子 20261204、样本标准差 ddof=1。指标均以比例给出。
同一训练实例在各测试集上连续推理。E1 的 10 个重合基线在 E3 中另存同一预测，不能视为独立重复。
每次完整导出后在 completed 下记录训练完成。中断后重新运行 train.py 会跳过已完成实例。
训练期间请勿并行启动第二份训练。未保留大体积模型权重。

复现命令（在 ra 项目根目录，使用原 Conda 环境）
O=outputs/APIN-D-26-13472_revision/analysis/supp_outputs
PY=/opt/miniconda3/bin/python
"$PY" "$O/build_natural_conflict_eval.py"
"$PY" "$O/run_vader_supp.py"
caffeinate -i "$PY" -u "$O/train.py" >> "$O/training.log" 2>&1
"$PY" "$O/refresh.py"

refresh.py 重新计算汇总并检查预测行、标识、概率与重复基线。新训练与历史 MPS/CUDA 结果须分别报告。
