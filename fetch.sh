#!/bin/bash
set -eu
mkdir -p data models results
fetch(){
  if [ ! -s "$2" ]; then
    curl -fsSL --retry 2 --connect-timeout 15 --speed-limit 5000 --speed-time 45 "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
fetch https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip data/afqmc.zip
echo '5a4cb1556b833010c329fa2ad2207d9e98fc94071b7e474015e9dd7c385db4dc  data/afqmc.zip' | shasum -a 256 -c -
if [ "${1:-data}" = data ]; then unzip -oq data/afqmc.zip -d data; fi
case "${1:-data}" in
bert) repo=uer/chinese_roberta_L-2_H-128; rev=151f4204cbb5784c4126a89a94ef0bb044273ac0; files="vocab.txt pytorch_model.bin";;
qwen) repo=mlx-community/Qwen3-4B-4bit; rev=4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25; files="added_tokens.json merges.txt tokenizer.json vocab.json model.safetensors.index.json model.safetensors";;
data) exit 0;;
*) exit 1;;
esac
mkdir -p models/$1
for f in config.json tokenizer_config.json special_tokens_map.json $files; do
  echo "$f"
  fetch https://huggingface.co/$repo/resolve/$rev/$f models/$1/$f
done
