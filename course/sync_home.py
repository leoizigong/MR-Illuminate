"""保留上游 README，将课程报告同步到首页顶部。"""
from pathlib import Path
root = Path(__file__).resolve().parent.parent
home = root / "README.md"
marker = "<!-- ORIGINAL-README -->"
original = home.read_text(encoding="utf8").split(marker)[-1].lstrip()
report = (root / "report.md").read_text(encoding="utf8").rstrip()
link = "[单独阅读课程报告](report.md) · [原项目说明](#upstream)\n\n"
home.write_text(link+report+'\n\n---\n\n<a id="upstream"></a>\n\n'+marker+'\n\n'+original,encoding="utf8")
