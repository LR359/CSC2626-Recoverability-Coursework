"""Headless-browser interaction checks for the self-contained telemetry report."""

import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from course_selector.common import BASE, sha, write

CHECK = r"""
<script>
try {
  if(document.querySelectorAll('#matrix tr').length!==10)throw Error('matrix rows');
  if(document.querySelectorAll('#summary tr').length!==10)throw Error('summary rows');
  let visits=0,frames=0;
  for(const c of Array.from(cs.options).map(o=>o.value)) {
    cs.value=c;setContext();
    for(const a of Array.from(as.options).map(o=>o.value)) {
      as.value=a;setArm();visits++;
      if(current.names.length!==12)throw Error('actor roster');
      if(!document.querySelector('#stats').textContent.includes(current.result.status))throw Error('status');
      for(const i of [0,Math.floor(Number(seek.max)/2),Number(seek.max)]) {
        seek.value=i;seek.dispatchEvent(new Event('input'));frames++;
        if(document.querySelectorAll('#actors tr').length!==13)throw Error('actor table');
        if(!document.querySelector('#clock').textContent.includes(current.frames[i][0].toFixed(2)))throw Error('time');
        if(current.frames[i][1].some(row=>row.some(x=>!Number.isFinite(x))))throw Error('finite geometry');
      }
    }
  }
  if(visits!==87)throw Error('execution count');
  cs.value='s00_open';setContext();
  as.value='s00_open_reference';setArm();
  seek.value=28;draw();
  document.querySelector('#play').click();
  if(!playing)throw Error('play toggle');
  tick(last+201);
  if(Number(seek.value)!==29)throw Error('play advance');
  document.querySelector('#play').click();
  if(playing)throw Error('pause toggle');
  document.documentElement.setAttribute('data-viewer-qa',JSON.stringify({status:'PASS',executions:visits,frame_checks:frames,play_pause:true}));
} catch(e) {
  document.documentElement.setAttribute('data-viewer-qa',JSON.stringify({status:'FAIL',error:String(e)}));
}
</script>
"""


def main():
    executable = shutil.which("google-chrome") or shutil.which("chromium")
    assert executable
    source = BASE / "index.html"
    with tempfile.TemporaryDirectory(prefix="selector-viewer-") as temp:
        temp = Path(temp)
        page = temp / "check.html"
        page.write_text(source.read_text().replace("</html>", CHECK + "</html>"))
        with (temp / "dom.html").open("w") as out, (temp / "browser.log").open("w") as log:
            subprocess.run(
                [
                    executable,
                    "--headless",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-background-networking",
                    "--disable-extensions",
                    "--user-data-dir=" + str(temp / "profile"),
                    "--window-size=1440,2700",
                    "--run-all-compositor-stages-before-draw",
                    "--screenshot=" + str(BASE / "viewer_checked.png"),
                    "--dump-dom",
                    "--timeout=10000",
                    page.as_uri(),
                ],
                stdout=out,
                stderr=log,
                check=True,
                timeout=60,
            )
        match = re.search(r'data-viewer-qa="([^"]+)"', (temp / "dom.html").read_text())
        assert match, (temp / "browser.log").read_text()
        result = json.loads(html.unescape(match.group(1)))
        assert result["status"] == "PASS", result
        result.update(
            html_sha256=sha(source),
            browser=executable,
            scope="All context and condition controls, first/mid/final frame, roster/status rendering and play/pause advancement; native camera rendering not claimed",
        )
        write(BASE / "VIEWER_VERIFICATION.json", result)
        print(result)


if __name__ == "__main__":
    main()
