# ML adapter boundary

`backend/ml` contains explicit adapters for the model types described in the
patent: disease classification and severity, crop suitability, fertilizer
suitability, irrigation requirement, yield prediction, and agricultural risk
prediction.

Plant health uses actual photo pixels and local Ultralytics checkpoints. Install
the dependencies in requirements-plant-health.txt in the backend's Python
environment. Keep the existing checkpoints in models/ or point
PLANT_HEALTH_MODEL_DIR at the server's model directory. The server enables
restricted checkpoint loading and selects a weight file only from the crop
registry. The endpoint accepts JPG, PNG, and WebP. Processing stays on the
AgroNexus server, and the endpoint does not store the photo.

Each model covers the labels it was trained for. A matching label is a possible
finding. No matching label gives an unclear result. A model with a healthy label
can report healthy appearance in the photo. Field calibration and validation
remain necessary before using model results to make treatment decisions.

The V2 research adapters serve internal simulations. Plant health does not call
those adapters.
