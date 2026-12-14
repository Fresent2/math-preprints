# 辫子字、经典量与有向记录

数据取自 [KnotInfo](https://knotinfo.org/) 与 [LinkInfo](https://linkinfo.knotinfo.org/) 所对应的 database_knotinfo 2026.9.1。冻结来源为 source.jsonl，原 CSV 的 SHA-256 见 source_hashes.json，许可见 KnotInfo_LICENSE.txt。原库与作者名见论文文献。使用已有冻结数据无须联网。

- **输入。** 2,977 个十二交叉以内素结代表，加平凡结和四个链环条目形成 2,982 条来源记录。另算 trefoil 镜像与 8_17、11n_34、11n_42 的反向，共 2,986 条。链环含正负 Hopf、Whitehead、Borromean。名称沿用表内下划线。3_1 在此数据中用正生成元的三次幂。
- **辫子。** n 为股数，正负 j 分别为生成元及逆。矩阵按书写顺序相乘，列向量先作用最右因子。取镜像对所有字母变号，整体反向只颠倒顺序。10_125 的原表辫子字须取镜像与表内经典量相配，已保留 source_mirror 标志。未把多项式相同当成结型同一的证明。
- **经典量。** classical.jsonl 的 J、H、K、A 是 Jones、HOMFLY-PT、Kauffman、单变量 Alexander 或链环 Conway 特化，项为 [第一变量指数,第二变量指数,系数]。根变量、符号和链环特化精确定义见 [polynomials.py](../symbolic_computations/polynomials.py) 与 [database.py](../symbolic_computations/database.py)。Jones 用 Hecke 特化与括号独立核对，Kauffman 用正则同痕递归。链环的 Conway 核对约定见 table_polynomials。没有声称重算多变量 Alexander。
- **计数。** values.jsonl 中 [a,b] 表示 a+b√2，M11 项是普通计数，与带经度特征标的构造有别。values647、values967、values1823 和 values1459 分别配套同名 comparison 文件。equal_classical_pairs.csv 列出四项相同的 103 对，pair_audit967.csv 包含至少一种相同的 2,741 对。Conway 11n_34 与 Kinoshita–Terasaka 11n_42 的 I59 分别为 729+√2、393+√2。
- **方向。** oriented 下各代码的 json 含群和类参数，jsonl 每行 [名称, 原字直方图, 反向直方图]。values_oriented.jsonl 保存合并前的幂系数与四种操作余数。对结的四个值按原向、镜像、反向、反向镜像排列。oriented_residues.csv 是选择对称轨道代表后的排序表。比较仅针对素结代表扩展的 8,562 项，非素结附行供校验，不能将大型类的单类计数误认成任意多分支链环的全部子链环和。
- **复核。** comparison_oriented.json 给出对称型、维数与计数。CDS13.csv 列出文献的 13 组例子。分圆整基证明等式，非零模差证明不等。镜像由逆字和酉性得到。全量额外直接镜像检查已完成九类，E11 额外检查未全做完，原、反向数据和分圆表均完整。

