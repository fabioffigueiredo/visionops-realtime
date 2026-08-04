# Architecture

```mermaid
flowchart LR
    A[Open image or video] --> B[Input limits and decoding]
    B --> C[YOLO lightweight detector]
    C --> D[ByteTrack for video]
    C --> E[FastAPI response]
    D --> E
    E --> F[Latency, confidence and class metrics]
    F --> G[PSI drift indicator]
    C -. optional export .-> H[ONNX or Core ML]
    F -. optional logging .-> I[MLflow]
```

The service does not persist images. Tracking IDs are ephemeral and do not represent identity.

