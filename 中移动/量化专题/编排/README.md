# 文稿与工作簿的重建

只阅读或编辑可直接打开随包 PDF、Word 和 Excel。下面的命令用于从本目录的章节源码、实验原始记录重新生成文档。运行前可在包根目录用 `python -B 实验/scripts/recompute.py` 核验电子文件并重算统计。

## 环境

本版使用 Linux、Python 3.12、LibreOffice 24.2、Fontconfig、Noto Sans CJK SC、Noto Serif CJK SC、Liberation Sans、Liberation Serif、DejaVu Sans 及 DejaVu Sans Mono。版式和绘图依赖列在 `requirements.txt`。建议使用单独的文稿环境。推理引擎的依赖与此处文稿编排相互独立。

进入复核包中的 `编排` 目录，在具有上述字体的环境中执行以下命令。输出目录使用新的绝对路径。以系统中的 libreoffice 作为转换器，另有安装位置时可通过环境变量 OFFICE 指定可执行文件。

```bash
python -m pip install -r requirements.txt
bash export.sh /absolute/path/to/new_output
```

| 文件 | 用途 |
|---|---|
| chapter.editable.docx | 带字体的可编辑文稿 |
| chapter.review.pdf | 带分级书签和交叉链接的完整版 |
| chapter.reader.pdf | 原方案对照索引与十页选读 |
| chapter.sample.pdf | 仅保留十张原选页 |
| chapter.xlsx | 实验工作簿 |
| manuscript | 由同一套正文、表格和原始插图生成的 Markdown 文稿 |
| chapter.check.json、chapter.xlsx.check.json | 正文和表格复核结果 |

## 在源码中修改

每个 `s01.py` 至 `s11.py` 文件对应一个节，`P` 的第一个参数是本章独立页码。正文与图表由 `build.py`、`report.py`、`graph.py` 生成。第 2 页的目录与章节页号相互关联。工作簿由 `workbook.py` 读取实验记录。改动实验字段时同步检查 `实验/scripts/evidence.py` 与 `integrity.py`。

文稿采用 A4 和显式分页。字体版本或办公套件不同时，排版可能略有变化。长段落或表格内容变化后，`fit.json` 提供每页行距、表格行高比例及段间距调整。导出时复核 72 页、标题位置、来源标记、页脚、内外链接、图表序号和文本范围。工作簿另用 Calc 重新计算后逐格对照。图形的数据标签由数值记录生成。

文稿中的 Noto 中文字体仅嵌入已使用的字符及基本西文。增加新文字时可安装相应字体，或在改动章节源码后重新生成。字体随附说明见 `字体说明`。
