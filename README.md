# SoccerNet Game State Reconstruction (GSR)

Pipeline de *Game State Reconstruction* pour le football : estimation de l'homographie terrain, détection et tracking des joueurs, ré-identification (ReID) et reconnaissance du rôle / de l'équipe / du numéro de maillot.

## 🚀 Lancer le pipeline (API Docker ou sbatch)

Le code peut être lancé de **deux façons** :

| Mode | Quand l'utiliser | Point d'entrée |
|---|---|---|
| **A. API dans un Docker** | Service permanent qui tourne en fond et **attend des jobs** (une vidéo envoyée = un job) | `jersey_model/api_finetune.py` (FastAPI, port 8000) |
| **B. Fichier `sbatch`** | **Une seule inférence** ponctuelle sur un cluster GPU Slurm, sur des frames déjà présentes sur disque | `cluster_launch_kit/sbatch/pipeline.sbatch` |

Les deux modes appellent exactement les mêmes scripts, dans le même ordre :

```
kpts.py                       → homographie / keypoints terrain (.npy)
inference_soccernetGSR.py     → YOLOX + Deep-EIoU + ReID + RTMPose + CLIP maillot
IDATR/rmv_doub_bbox.py        → suppression des boîtes en double
IDATR/gen_tracklets.py        → regroupement en tracklets (ReID)
IDATR/refine_tracklets.py     → fusion / découpe des tracklets
IDATR/create_court_file.py    → projection pixel → coordonnées terrain
write_json_file_team.py       → <video_name>.json final
visualize_prediction_results.py → frames annotées
```

---

### 1. Fichiers et chemins à mettre en place

Le dossier [`cluster_launch_kit/`](cluster_launch_kit/) regroupe les scripts d'orchestration (version à jour avec le gate RTMPose).
Pour un lancement `sbatch`, on se place dans ce dossier et on y ajoute (copie ou lien symbolique depuis la racine du repo) les éléments ci-dessous.

#### 1.1 Arborescence attendue

```
<RACINE>/                              ← racine du projet = dossier depuis lequel on lance
├── configs/config.yaml                ← À ÉDITER (DATA_DIR + chemins des checkpoints)
├── checkpoints/                       ← À COPIER (poids, plusieurs Go, non versionnés)
│   ├── yolox_soccernet.pth.tar              détecteur joueurs/ballon
│   ├── sports_model.pth.tar-60              ReID (REID + IDATR)
│   ├── SoccernetGSR_EfficientNet_Best.pth   keypoints / homographie (kpts.py)
│   ├── CLIP_Jersey.pth                      tête CLIP numéro/couleur/rôle
│   └── lora_model_jersey_role_soccernet/    (seulement si JERSEY_MODE: LLAMA)
├── exp/yolox_x_soccernet.py           ← config YOLOX (TRACKER.EXP_FILE), vient du repo complet
├── template/                          ← déjà présent (utilisé par kpts.py, chemin codé en dur)
├── sfr/template/                      ← déjà présent (Radar.png, utilisé par create_court + visualize)
├── logs/                              ← doit exister AVANT un sbatch (sinon le job ne démarre pas)
└── data/                              ← vidéos / frames / sorties (= DATA_DIR)
    └── test/                          ← = DATA_SETS (split)
        └── <video_name>/
            ├── img1/000001.jpg, 000002.jpg, ...   ← ENTRÉE (frames JPEG, 25 fps)
            ├── *.npy                               ← sortie kpts.py
            ├── interpolate_<video_name>.txt        ← sortie inference
            ├── <video_name>.json                   ← RÉSULTAT FINAL
            ├── orientation_debug/                  ← crops de debug RTMPose
            └── visualization/Predict_Visualization/ ← frames annotées
```

> Les librairies `yolox`, `reid`, `sfr` (code des modèles) ne sont **pas** dans ce
> bundle : elles viennent du clone complet du repo, installé avec
> `pip install -e .` depuis la vraie racine du repo.

#### 1.2 `configs/config.yaml` — ce qu'il faut modifier

```yaml
DATA_DIR  : '/chemin/absolu/vers/data/'     # dossier qui contient <split>/<video_name>/img1/
DATA_SETS : ['test']                         # sous-dossier(s) de DATA_DIR à traiter
JERSEY_MODE : 'CLIP'                         # 'CLIP' (défaut) ou 'LLAMA'

TRACKER: { MODEL_PATH: 'checkpoints/yolox_soccernet.pth.tar', EXP_FILE: 'exp/yolox_x_soccernet.py' }
REID:    { MODEL_PATH: 'checkpoints/sports_model.pth.tar-60' }
IDATR:   { MODEL_PATH: 'checkpoints/sports_model.pth.tar-60' }
SFR:     { MODEL_PATH: 'checkpoints/SoccernetGSR_EfficientNet_Best.pth',
           KPTS_PATH: 'sfr/template/soccernet_template_97.npy',
           TEMPLATE_PATH: 'sfr/template/Radar.png' }
CLIP:    { MODEL_PATH: 'checkpoints/CLIP_Jersey.pth' }
LLAMA:   { MODEL_PATH: 'checkpoints/lora_model_jersey_role_soccernet' }
```

Les chemins relatifs (`checkpoints/...`, `sfr/...`, `exp/...`) sont résolus
**depuis le dossier courant** → toujours lancer depuis la racine du projet.
`DATA_DIR` doit de préférence être un chemin **absolu**.

#### 1.3 Fichiers à télécharger à l'avance (cluster sans internet)

| Fichier | Où le mettre | Pourquoi |
|---|---|---|
| Modèle RTMPose `.onnx` | n'importe où, puis `export RTMPOSE_ONNX_PATH=/chemin/rtmpose.onnx` | `pose_orientation.py` refuse de démarrer sans ce fichier local |
| Backbone CLIP `ViT-L-14.pt` | `~/.cache/clip/` | `clip.load("ViT-L/14")` le télécharge sinon depuis internet |

#### 1.4 Variables d'environnement utiles

| Variable | Défaut | Rôle |
|---|---|---|
| `RTMPOSE_ONNX_PATH` | *(vide → erreur)* | chemin du modèle RTMPose `.onnx` — **obligatoire** |
| `RTMPOSE_DEVICE` | `cuda` | device RTMPose |
| `BACKFACING_SCORE_THRESH` | `0.0` | seuil "de dos" du gate RTMPose |
| `BACKFACING_GEOM_KEYPOINT_CONF_THRESH` | `0.3` | confiance min. des keypoints épaules/hanches |
| `CLIP_ROLE_MIN_AGREEMENT` | `3` | nb de votes concordants pour figer le rôle d'un track |
| `SAVE_ORIENTATION_DEBUG` | `1` | `0` pour désactiver les crops de debug |
| `ORIENTATION_DEBUG_SAMPLE_RATE` | `100` | 1 crop de debug sauvé toutes les N détections |
| `TORCH_FORCE_WEIGHTS_ONLY_LOAD` | — | mettre à `0` (les checkpoints ne sont pas `weights_only`) |

---

### 2. Mode A — API dans un Docker (service qui attend les jobs)

Le conteneur lance `jersey_model/api_finetune.py` (FastAPI/uvicorn, port **8000**).
Il tourne en permanence ; chaque appel à `/start-pipeline` crée un job mis en
file d'attente. **Un seul job s'exécute à la fois** (les autres attendent).

Pour chaque job, l'API :
1. télécharge `<video_name>.{mp4,mkv,avi,mov}` depuis le bucket MinIO,
2. extrait les frames avec ffmpeg → `DATA_DIR/test/<video_name>/img1/`,
3. génère une config temporaire `DATA_DIR/config_<video_name>.yaml` (copie de `CONFIG_PATH` avec `DATA_DIR` forcé),
4. enchaîne toute la chaîne ci-dessus sur cette seule vidéo,
5. construit `<video_name>_visualization.mp4` et l'upload sur MinIO sous `<video_name>_inferred.mp4`.

#### 2.1 Construire l'image

Le Dockerfile de référence est `cluster_launch_kit/docker_reference/Dockerfile.api` (base NGC
`nvcr.io/nvidia/pytorch:25.08-py3`). Il fait `COPY SoccernetGSR/ ...`, donc le
**contexte de build est le dossier parent** du repo :

```bash
cd /chemin/vers/parent_du_repo          # dossier qui contient SoccernetGSR/
docker build -f SoccernetGSR/cluster_launch_kit/docker_reference/Dockerfile.api -t soccernet-gsr-api .
```

> `TORCH_CUDA_ARCH_LIST=12.1` dans le Dockerfile cible le GB10 / DGX Spark :
> à adapter à l'architecture GPU de la machine cible.

#### 2.2 Lancer le conteneur

Dans le conteneur, le projet est en `/app/SoccernetGSR`. On monte les données,
les checkpoints et les modèles hors image :

```bash
docker run -d --gpus all --name gsr-api -p 8000:8000 \
  -v /chemin/hote/data:/app/SoccernetGSR/data \
  -v /chemin/hote/checkpoints:/app/SoccernetGSR/checkpoints \
  -v /chemin/hote/rtmpose:/models/rtmpose \
  -v /chemin/hote/clip_cache:/root/.cache/clip \
  -e RTMPOSE_ONNX_PATH=/models/rtmpose/rtmpose.onnx \
  -e DATA_DIR=/app/SoccernetGSR/data \
  -e CONFIG_PATH=/app/SoccernetGSR/configs/config.yaml \
  -e MINIO_ENDPOINT=minio.mon-domaine:9000 \
  -e MINIO_ACCESS_KEY=xxx -e MINIO_SECRET_KEY=yyy \
  -e MINIO_BUCKET=videos -e MINIO_SECURE=false \
  -e FRAME_FPS=25 \
  soccernet-gsr-api
```

| Variable API | Défaut | Rôle |
|---|---|---|
| `DATA_DIR` | `<projet>/data` | dossier de travail (vidéos, frames, sorties) |
| `CONFIG_PATH` | `<projet>/configs/config.yaml` | config de base, recopiée/patchée pour chaque job |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | `uefa.mont.priv:9000` / `admin` / … | stockage des vidéos (entrée + MP4 de sortie) |
| `MINIO_BUCKET` / `MINIO_SECURE` | `videos` / `false` | bucket et HTTPS |
| `FRAME_FPS` | `25` | fps d'extraction des frames et de la vidéo de sortie |

Sans Docker, on peut lancer le même service directement :

```bash
conda activate SoccernetGSR
export RTMPOSE_ONNX_PATH=/chemin/rtmpose.onnx
python jersey_model/api_finetune.py      # écoute sur 0.0.0.0:8000
```

#### 2.3 Envoyer et suivre un job

```bash
# 1. la vidéo doit être présente dans le bucket MinIO : videos/match01.mp4
# 2. lancer le job
curl -X POST "http://<hote>:8000/start-pipeline?video_name=match01&user_id=1"
# → {"job_id": "…", "status": "queued", "video_name": "match01"}

curl http://<hote>:8000/status/<job_id>          # étape en cours + logs
curl http://<hote>:8000/result/<job_id>          # JSON final
curl -o out.mp4 http://<hote>:8000/result-video/<job_id>   # vidéo annotée
curl http://<hote>:8000/jobs                     # tous les jobs
curl http://<hote>:8000/health
```

Sorties sur disque : `DATA_DIR/test/match01/match01.json` et
`DATA_DIR/test/match01/match01_visualization.mp4`.

---

### 3. Mode B — `sbatch` pour une inférence unique (Slurm)

Pas d'API, pas de MinIO : le pipeline tourne directement sur les frames déjà
présentes dans `DATA_DIR/<split>/<video_name>/img1/`.

#### 3.1 Préparer les frames

```bash
mkdir -p data/test/match01/img1
ffmpeg -i match01.mp4 -vf fps=25 -q:v 2 data/test/match01/img1/%06d.jpg
```

#### 3.2 Lancer

```bash
cd SoccernetGSR/cluster_launch_kit     # IMPORTANT : lancer depuis ce dossier, pas depuis sbatch/
mkdir -p logs
sbatch sbatch/pipeline.sbatch
```

Chaque `.sbatch` fait `cd "$SLURM_SUBMIT_DIR"`, c'est-à-dire le dossier d'où
`sbatch` a été appelé — d'où l'obligation de soumettre depuis `cluster_launch_kit/`.
Logs : `logs/pipeline_<jobid>.out` / `.err`.

Ressources par défaut de `pipeline.sbatch` : `--gres=gpu:1 --cpus-per-task=16 --mem=32G --time=14:00:00`.

#### 3.3 Limiter le run à une seule vidéo

Sans `--video-name`, **chaque script traite toutes les vidéos** présentes dans
`DATA_DIR/<split>/`. Pour une inférence unique, soit `data/test/` ne contient
que la vidéo voulue, soit on ajoute `--video-name` dans `cluster_launch_kit/sbatch/pipeline.sbatch` :

```bash
VIDEO=match01
export RTMPOSE_ONNX_PATH=/chemin/rtmpose.onnx
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

python kpts.py --data-root data/test --video-name $VIDEO
python inference_soccernetGSR.py   --config configs/config.yaml --video-name $VIDEO
python IDATR/rmv_doub_bbox.py      --config configs/config.yaml --video-name $VIDEO
python IDATR/gen_tracklets.py      --config configs/config.yaml --video-name $VIDEO
python IDATR/refine_tracklets.py   --config configs/config.yaml --video-name $VIDEO
python IDATR/create_court_file.py  --config configs/config.yaml --video-name $VIDEO
python write_json_file_team.py     --config configs/config.yaml --video-name $VIDEO
python visualize_prediction_results.py --config configs/config.yaml --video-name $VIDEO
```

(`kpts.py` n'a pas d'option `--config` : ses chemins de checkpoint/template sont
codés en dur relativement à la racine.)

#### 3.4 Lancer une seule étape

| Script | Exécute |
|---|---|
| `sbatch/kpts.sbatch` | `kpts.py` |
| `sbatch/inference.sbatch` | `inference_soccernetGSR.py` |
| `sbatch/refin_tracklets.sbatch` | `refine_tracklets.sh` (rmv_doub_bbox → gen → refine → create_court) |
| `sbatch/create_court.sbatch` | `create_court.sh` (create_court_file.py seul) |
| `sbatch/wirte_json.sbatch` | `write_json_file_team.py` |
| `sbatch/visualize.sbatch` | `visualize_prediction_results.py` |

---

### 4. Installation de l'environnement (les deux modes hors Docker)

```bash
git clone <repo> && cd SoccernetGSR
conda create -n SoccernetGSR python=3.12 && conda activate SoccernetGSR
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # adapter à votre CUDA
pip install numpy cython
pip install -r requirements.txt            # inclut rtmlib + onnxruntime-gpu
pip install git+https://github.com/openai/CLIP.git
pip install -e .                           # compile l'extension yolox._C (depuis la racine du repo complet)
```

En cas de conflit de versions, `cluster_launch_kit/docker_reference/Dockerfile.api` liste les
contournements testés (`numpy<2`, `dill==0.3.8`, pin OpenCV, `torchreid` avec
`--no-build-isolation`, patch `torch.load`).

---

### 5. Checklist rapide

- [ ] `configs/config.yaml` : `DATA_DIR` absolu correct, checkpoints présents aux chemins indiqués
- [ ] `checkpoints/` copié, `exp/yolox_x_soccernet.py` présent
- [ ] `RTMPOSE_ONNX_PATH` pointe vers un `.onnx` local
- [ ] `~/.cache/clip/ViT-L-14.pt` présent si pas d'internet
- [ ] **API** : MinIO joignable, vidéo dans le bucket, port 8000 ouvert
- [ ] **sbatch** : frames dans `data/test/<video_name>/img1/`, dossier `logs/` créé, `sbatch` lancé depuis la racine

---

## Installation

### Prerequisites
- Linux
- NVIDIA GPU + CUDA
- Python 3.12
- Conda

### Step-by-Step Installation

1.  **Create a Virtual Environment**
    ```bash
    conda create -n SoccernetGSR python=3.12
    conda activate SoccernetGSR
    ```

2.  **Install PyTorch**
    Install PyTorch compatible with your CUDA version. For example (CUDA 12.1):
    ```bash
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    ```

3.  **Install Dependencies**
    ```bash
    # Install build dependencies first
    pip install numpy cython

    # Install main requirements
    pip install -r requirements.txt
    ```
    
    *Note: Some packages might need to be installed from source with specific flags:*
    ```bash
    # Install CLIP from source
    pip install git+https://github.com/openai/CLIP.git

    # Install packages requiring numpy/cython during build
    pip install git+https://github.com/KaiyangZhou/deep-person-reid.git --no-build-isolation
    pip install 'git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI' --no-build-isolation
    ```

4.  **Setup Project**
    ```bash
    python setup.py develop
    ```

## Data Preparation

Ensure your data is organized as follows:
```
data/
  SoccerNetGS/
    test/
    challenge/
```
Update `conf 4: Format Conversionigs/config.yaml` with the correct `DATA_DIR`.

## Usage

### Step 1: Download Weights
Download the required model weights from Google Drive.
```bash
python download_properties.py
```

### Step 2:  4: Format ConversionHomography Estimation
Run `kpts.py` to generate homography matrices (`.npy` files) for the video frames.
```bash
python kpts.py
```

### Step 3: Inference (Tracking & Recognition)
Run the main inference script to perform player tracking, ReID, and jersey number/role recognition.
You can choose between **CLIP** (faster) and **LLAMA** (more accurate) for jersey recognition by setting `JERSEY_MODE` in `configs/config.yaml`.

```bash
python inference_soccernetGSR.py
```

### Step 4: Tracking Results Post Processing using IDATR
Perform ID-Aware Tracklets Refinement (IDATR) using the initial tracklet results from step 3.
```bash
./refine_tracklets.sh
```

### Step 5: Format Conversion
Convert the inference results into the required JSON format for evaluation.
```bash
python write_json_file_team.py
```

### Step 6: Evaluation
Use the `sn-trackeval` toolkit to evaluate the results.
```bash
python ./sn-trackeval/scripts/run_soccernet_gs.py \
    --GT_FOLDER /path/to/SoccerNetGS \
    --TRACKERS_FOLDER /path/to/Pred_SN_GS2025/ \
    --TRACKER_SUB_FOLDER "" \
    --SPLIT_TO_EVAL "test"
```

### Step 7: Visualize Prediction Results
Run the script to visualize the generated JSON files:

```bash
python visualize_prediction_results.py --json_dir results/predicted_SNGamestate_results/test
```

## Models

Ensure you have the following checkpoints in the `checkpoints/` directory:
- YOLOX: `yolox_soccernet.pth.tar`
- ReID (OSNet): `sports_model.pth.tar-60`
- SFR (Keypoints): `SoccernetGSR_EfficientNet_Best.pth`
- CLIP Jersey Model: `CLIP_Jersey.pth`
- LLaMA Model: `lora_model_jersey_role_soccernet`

## Acknowledgements

This project builds upon:
- [SoccerNet](https://www.soccer-net.org/)
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- [DeepEIOU](https://github.com/hsiangwei0903/Deep-EIoU)
- [GTA](https://github.com/sjc042/gta-link)
- [Torchreid](https://github.com/KaiyangZhou/deep-person-reid)
- [CLIP](https://github.com/openai/CLIP)
