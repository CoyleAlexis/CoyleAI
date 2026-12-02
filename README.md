# CoyleAI

CoyleAI is a personal collection of small Python projects for learning how artificial intelligence works. The examples progress from manual neural-network math to tokenization and language models. They are educational experiments rather than a single packaged application.

## Projects

### `lm_basics/micrograd.py` — automatic differentiation and an MLP

Implements a scalar `Value` type that records arithmetic operations and computes gradients with backpropagation. It then uses that engine to train a small multilayer perceptron on a tiny hand-written dataset. The goal is to make computation graphs, derivatives, and gradient-based learning visible instead of hiding them behind a framework.

### `lm_basics/main.py` — neural network from scratch with NumPy

Builds dense layers, ReLU and softmax activations, categorical cross-entropy, and stochastic gradient descent manually. It trains on NNFS's two-dimensional spiral dataset to practice forward passes, loss calculation, backpropagation, and parameter updates.

### `name_lm/charNN.py` — character-level name generation

Maps characters to integer IDs and trains a multilayer neural network in PyTorch to predict the next character from a five-character context. It splits the names into training, validation, and test sets, and samples new name-like strings from the learned model.

### `tokenization/tokenizer.py` — byte-pair encoding (BPE)

Starts with UTF-8 bytes, repeatedly merges the most frequent adjacent token pair, and builds a vocabulary. It also records merge statistics, plots token-count and timing information, exports the vocabulary to CSV, and includes encode/decode helpers. Run it from the `tokenization` directory because it reads `text.txt` by relative path.

### `miniGPT/train.py` — a small GPT-style language model

Creates a character vocabulary from `input.txt`, divides the text into training and validation portions, and trains a decoder-only transformer with causal self-attention. It can save and load a `miniGPT.pth` checkpoint and generate text. Run it from the `miniGPT` directory because its data and checkpoint paths are relative to the current directory. The script uses CUDA when PyTorch detects it and otherwise runs on the CPU.

## Setup

Python 3.12 or newer is recommended for the current pinned NumPy and Matplotlib releases. Create and activate a virtual environment from the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the shared dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements file includes the PyTorch CUDA 12.8 wheel index. For a CUDA-capable NVIDIA system, install PyTorch from the CUDA 12.8 index explicitly:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only PyTorch, use the CPU wheel index instead:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

PyTorch's CUDA build still needs a compatible NVIDIA GPU and driver. Check GPU availability with:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Running the examples

From the repository root:

```powershell
python lm_basics/micrograd.py
python lm_basics/main.py
python name_lm/charNN.py
```

Run the tokenizer and miniGPT with their project folder as the working directory so their relative input and output paths resolve:

```powershell
Set-Location tokenization
python tokenizer.py
Set-Location ..\miniGPT
python train.py
```

`name_lm/charNN.py` runs 200,000 training iterations, `lm_basics/micrograd.py` runs 100,000, and `miniGPT/train.py` trains when no checkpoint is present. These scripts can take time and print progress while running.

---

# CoyleAI (français)

CoyleAI est un ensemble personnel de petits projets Python pour apprendre le fonctionnement de l’intelligence artificielle. Les exemples vont des calculs manuels d’un réseau de neurones à la tokenisation et aux modèles de langage. Ce sont des expériences pédagogiques, et non une seule application complète.

## Projets

### `lm_basics/micrograd.py` — différentiation automatique et perceptron multicouche

Le script implémente un type `Value` scalaire qui conserve les opérations arithmétiques et calcule les gradients par rétropropagation. Il s’en sert ensuite pour entraîner un petit perceptron multicouche sur un jeu de données écrit directement dans le fichier. L’objectif est de rendre visibles les graphes de calcul, les dérivées et l’apprentissage par gradient, sans les cacher derrière un framework.

### `lm_basics/main.py` — réseau de neurones construit avec NumPy

Le script implémente manuellement les couches denses, les activations ReLU et softmax, l’entropie croisée catégorielle et la descente de gradient stochastique. Il entraîne le réseau sur le jeu de données en spirale bidimensionnelle de NNFS afin de pratiquer la propagation avant, le calcul de la perte, la rétropropagation et la mise à jour des paramètres.

### `name_lm/charNN.py` — génération de noms caractère par caractère

Le script associe des identifiants numériques aux caractères et entraîne avec PyTorch un réseau multicouche qui prédit le caractère suivant à partir d’un contexte de cinq caractères. Il sépare les noms en ensembles d’entraînement, de validation et de test, puis échantillonne de nouveaux noms à partir du modèle appris.

### `tokenization/tokenizer.py` — encodage par paires d’octets (BPE)

Le script commence avec les octets UTF-8, puis fusionne à répétition les paires de jetons adjacents les plus fréquentes pour construire un vocabulaire. Il enregistre aussi des statistiques, produit des graphiques sur le nombre de jetons et le temps d’exécution, exporte le vocabulaire en CSV et fournit des fonctions d’encodage et de décodage. Lancez-le depuis le dossier `tokenization`, car il lit `text.txt` avec un chemin relatif.

### `miniGPT/train.py` — petit modèle de langage de type GPT

Le script crée un vocabulaire de caractères à partir de `input.txt`, sépare le texte en données d’entraînement et de validation, puis entraîne un transformeur autorégressif avec attention causale. Il peut enregistrer et charger un point de contrôle `miniGPT.pth` et générer du texte. Lancez-le depuis le dossier `miniGPT`, car les chemins vers les données et le point de contrôle sont relatifs au dossier courant. Le script utilise CUDA lorsque PyTorch la détecte et revient au processeur sinon.

## Installation

Python 3.12 ou une version plus récente est recommandé pour les versions actuelles de NumPy et Matplotlib indiquées dans les dépendances. Depuis la racine du dépôt, créez et activez un environnement virtuel :

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Installez les dépendances communes :

```powershell
python -m pip install -r requirements.txt
```

Le fichier de dépendances inclut l’index des paquets PyTorch CUDA 12.8. Pour un système NVIDIA compatible CUDA, installez explicitement PyTorch depuis cet index :

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Pour une installation de PyTorch uniquement sur processeur, utilisez plutôt l’index CPU :

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

La version CUDA de PyTorch nécessite un GPU NVIDIA et un pilote compatibles. Vérifiez la disponibilité du GPU avec :

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Exécution des exemples

Depuis la racine du dépôt :

```powershell
python lm_basics/micrograd.py
python lm_basics/main.py
python name_lm/charNN.py
```

Lancez le tokenizer et miniGPT depuis leur dossier de projet afin que leurs chemins relatifs vers les fichiers d’entrée et de sortie fonctionnent :

```powershell
Set-Location tokenization
python tokenizer.py
Set-Location ..\miniGPT
python train.py
```

`name_lm/charNN.py` exécute 200 000 itérations d’entraînement, `lm_basics/micrograd.py` en exécute 100 000 et `miniGPT/train.py` démarre l’entraînement lorsqu’aucun point de contrôle n’existe. L’exécution peut prendre du temps et les scripts affichent leur progression.

