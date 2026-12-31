# Local architecture

## Components

```mermaid
flowchart LR
    N[Educational notebooks] --> P[scoutiq Python package]
    C[YAML and environment] --> P
    S[Local scripts] --> P
    P --> J[Joblib pipelines]
    P --> R[CSV and JSON metrics plus figures]
    P --> M[MLflow tracking]
    M --> D[(SQLite)]
    M --> A[Local artifacts and registry versions]
    J --> U[Streamlit]
    R --> U
    F[Processed profiles] --> U
```

## Data preprocessing

```mermaid
flowchart TD
    A[2653 raw rows] --> B[Check types, domains and player-season key]
    B --> C[Keep existing rates and derive G+A rates]
    C --> E[1319 earlier profiles]
    C --> L[1334 later profiles]
    E --> Q[Classification population]
    E --> J[One-to-one ID join with 900-minute eligibility]
    L --> J
    J --> G[808 eligible returners]
    G --> R[Earlier predictors and later target]
    G --> H[Paired IDs for retrieval]
    E --> W[Same-season dashboard search]
    L --> W
```

## Learning lifecycle

```mermaid
flowchart LR
    A[Define question and benchmark] --> B[Audit sample]
    B --> C[Freeze player IDs]
    C --> D[Fit folds on development IDs]
    D --> E[Lock validation winner]
    E --> F[Holdout evaluation and explanation]
    F --> G[Save artifacts and log experiments]
    G --> H[Local inference]
    H --> I[New season and independent validation]
```

The application never invokes a training script. For scouting it applies the saved scaler, chosen weights and direct distances to an already filtered pool. Evaluation uses the equivalent nearest-neighbor ordering for cosine retrieval. Registry versions cover the two supervised winners. Scouting depends on the gallery and settings, so its scaler, scoring code and configuration are versioned as run artifacts.
