#!/bin/bash
cd "$(dirname "$0")" || exit 1
python_path=data/pilot/bin/python
[ -x "$python_path" ] || python_path=.venv/bin/python
echo '中文短文本匹配实验 · 输入两条金融问句，直接回车退出'
while read -r -p '问句甲 > ' a && [ -n "$a" ]; do
  read -r -p '问句乙 > ' b || break
  [ -n "$b" ] || break
  "$python_path" compare.py --pair "$a" "$b" || exit 1
done
