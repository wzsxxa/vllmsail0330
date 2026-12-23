# 第十六章技术方案修订版与实验汇报

本目录对应 70 页修订稿，保留九节文字、28 幅插图、复核表及两种汇报的生成程序。`packedfont` 中的页码、图表位置和字体检查记录与交付的修订稿对应。早期 72 页版本的编排程序在同级的 `编排` 目录。

## 重建文件

在 Linux 下使用 Python 3.12、LibreOffice、fontconfig 和[量化编排依赖](../编排/requirements.txt)。字体要求见[初版编排说明](../编排/README.md)。本目录的程序沿用同级的实验结果、初版绘图程序和公式优化版 Word 模板。请保留整个量化专题目录结构。

在本目录运行以下命令，输出路径使用尚未创建的新目录。

```bash
bash rebuild.sh /tmp/chapter16-review
```

默认读取已归档的插图。需要从实验数据重绘时，在命令前设置 `REDRAW=1`。`FONTDIR` 可以指向独立的 Noto CJK 字体目录，`REPORT_FONTS_CONF` 可指定 fontconfig 配置，`SOFFICE` 可指定 LibreOffice 启动程序。系统字体和排版引擎会影响分页。

| 输出 | 内容 |
|---|---|
| `packedfont/chapter.docx`、`packedfont/chapter.pdf` | 带字体和交叉引用的章节及 PDF |
| `packedfont/records.xlsx` | 量化实验复核表 |
| `today/brief.md`、`today/brief.docx`、`today/brief.pdf` | 14 页实验汇报及文字源稿 |
| `today/one/brief.docx`、`today/one/brief.pdf` | 单页汇报 |

脚本会独立重算 `rounding.json`，校验表格、图题、书签与链接，核对原始计时、任务评分与汇报内容。只复查乘法顺序的舍入差异时，执行 `python -B rounding.py` 即可。
