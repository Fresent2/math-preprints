# 数学预印本 · Wentao Zeng

本仓库收录署名 **Wentao Zeng** 的数学与数学物理预印本。首批稿件由生成式 AI 辅助形成，研究四维 Chern–Simons 理论的 Nahm 边界、量子 W 代数及相关谱问题。下表的篇名链接到论文 PDF，源码目录包含排版所需的文件。

## Nahm 边界的几何与电流

| 预印本 | 研究内容 | 源码 |
| --- | --- | --- |
| [双端 Nahm 边界的单值拼合与量子零模障碍](articles/nahm-monodromy/nahm-monodromy.pdf)（中文） | 从两个端点的单值矩阵推导拼合条件。在实无节点分支上，用周期 Hill 算子的基态能量确定零模，再检验其量子修正能否定义为高斯态。 | [LaTeX 与计算](articles/nahm-monodromy/) |
| [Global Nahm Boundary Geometry and Completion in Four-Dimensional Chern–Simons Theory](articles/global-nahm-geometry/global-nahm-geometry.pdf) | 在指定的光滑复场域中分类椭圆谱曲线上的双端经典解，说明区间平行输运保留了哪些端点单值数据无法区分的自由度。 | [LaTeX](articles/global-nahm-geometry/) |
| [Physical Boundary Translations and Quantum Spectral Obstructions in Four-Dimensional Chern–Simons Theory](articles/boundary-translations/boundary-translations.pdf) | 计算实圆平移在相对边界复形上的作用，并用秩一 oper 的预解算子检验首个量子轮廓对易子。 | [LaTeX](articles/boundary-translations/) |
| [Periodic Nahm Sources and Continuous Trace Obstructions](articles/periodic-nahm-sources/periodic-nahm-sources.pdf) | 在周期半单鞍点附近追踪两个端点的物理源，计算其相对响应，并给出抵消发散迹项所需的条件。 | [LaTeX](articles/periodic-nahm-sources/) |
| [Three currents at a Nahm boundary of four-dimensional Chern–Simons theory](articles/three-current-residue/three-current-residue.pdf) | 对圆模 $(1,2,-3)$，分别用四维三次顶点和带源平坦方程得到树级连续两次留数 $54\alpha^2$。其中 $\alpha$ 由两点响应固定。 | [LaTeX 与计算](articles/three-current-residue/) |

## 量子对称性与非局域谱荷

| 预印本 | 研究内容 | 源码 |
| --- | --- | --- |
| [Locality Obstructions and Global Quantum Symmetries in Four-Dimensional Chern–Simons Theory](articles/locality-and-global-symmetries/locality-and-global-symmetries.pdf) | 在固定单值扇区的边界高斯模型中，给出局域二次生成态的 Hilbert–Schmidt 判据，并构造主 $SL(n)$ 层级的对易全局算符。 | [LaTeX](articles/locality-and-global-symmetries/) |
| [Quantum Corrections to Nonlocal Spectral Charges in Four-Dimensional Chern–Simons Theory](articles/nonlocal-spectral-charges/nonlocal-spectral-charges.pdf) | 在精确可解的阿贝尔模型中计算 Wick 谱荷的首个对易缺陷。二次与四次修正使轮廓荷在量子二阶、输出场次数不超过四的范围内对易。 | [LaTeX](articles/nonlocal-spectral-charges/) |
| [Nonlinear Oper Heat Fields at Four-Dimensional Chern–Simons Boundaries: Ultraviolet Limits and Spectral Jets](articles/oper-heat-fields/oper-heat-fields.pdf) | 比较固定空间分辨率和热尺度分辨率下的紫外极限，说明非线性三点函数在哪种尺度保留，以及微观 Weyl 顶点代数怎样出现。 | [LaTeX](articles/oper-heat-fields/) |

## 有限 Frobenius 约化与代数中心

| 预印本 | 研究内容 | 源码 |
| --- | --- | --- |
| [Finite Frobenius Drinfel’d–Sokolov Reduction and Circle Locality Obstructions](articles/finite-frobenius-ds/finite-frobenius-ds.pdf) | 对有限维交换 Frobenius 系数建立主 Drinfel’d–Sokolov 约化，推导低秩算符乘积，分析把有限公式推广到光滑圆周时出现的障碍。 | [LaTeX](articles/finite-frobenius-ds/) |
| [Critical Centers and Nodal Fibers of Frobenius W-Algebras](articles/critical-centers/critical-centers.pdf) | 求出两个具体有限约化的完整临界中心。例外的节点纤维出现需要无穷多个微分生成元的中心，从而可以检验取中心与基变换的次序。 | [LaTeX](articles/critical-centers/) |

## 编译与计算

下载仓库后，在相应文章目录执行 `latexmk -pdf main.tex` 可编译英文稿。中文稿使用 XeLaTeX 和 Fandol 字体，命令为 `latexmk -xelatex main.tex`。

中文零模论文和英文三电流论文各附 8 个计算检验，可在各自的文章目录执行 `python -X utf8 verify.py`。中文稿的检验使用 Python 标准库。英文稿的检验需要先执行 `python -m pip install -r requirements.txt` 安装 SymPy。
