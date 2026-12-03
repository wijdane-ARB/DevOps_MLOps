# __PROJECT_NAME__

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
git init -b main && dvc init
dvc repro                      # ingest -> prepare -> train -> evaluate
git add . && git commit -m "Initialisation"   # dvc.lock doit être versionné
pytest
uvicorn src.serve:app          # après dvc repro
```

| Dossier / fichier | Rôle |
|---|---|
| `src/` | code (ingestion, préparation, entraînement, évaluation, API) |
| `params.yaml`, `dvc.yaml` | paramètres et pipeline reproductible |
| `quality.yaml` | niveau de risque, propriétaire, seuils du projet |
| `docs/MODEL_CARD.md` | à compléter avant toute mise en production |
| `.github/` | appels aux workflows partagés, CODEOWNERS |

Données partagées : `dvc remote add -d storage <url>` puis `dvc push`.
