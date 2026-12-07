# MACF

## Dataset Downloads

- [DroneVehicle](https://github.com/VisDrone/DroneVehicle#baiduyun)
- [ATR-UMOD](https://github.com/supercpy/ATR-UMOD#download)
- [DRTV30K](https://github.com/wuwentao0708/DRTV30K#download)

## Main Experiment

```bash
for dataset in dronevehicle atr-umod drtv30k; do
    python -m macf predict --dataset "$dataset" --dataset-root "data/$dataset" --output "outputs/$dataset.jsonl" &&
    python -m macf evaluate --dataset "$dataset" --dataset-root "data/$dataset" --predictions "outputs/$dataset.jsonl" --output "outputs/$dataset.metrics.json"
done
```
