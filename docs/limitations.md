# Limitations and Future Work

## Current Limitations

- Spectral classification performance is evaluated using annotated material regions.
- RGB–HSI spatial correspondence is imperfect.
- Region-level fusion cannot recover missing foreground detections.
- Spectral refinement improves some categories while reducing performance for others.
- Filament segmentation remains particularly challenging.
- SVM decision margins are not calibrated confidence probabilities.
- The current implementation loads full hyperspectral cubes before selecting spectral bands.
- Serialized model size does not represent runtime memory consumption.
- CPU benchmarks do not include every stage of industrial acquisition and processing.
- External dataset validation and embedded hardware deployment have not been performed.

## Future Work

- Improved RGB–HSI spatial registration.
- Class-adaptive fusion strategies.
- Learned multimodal feature fusion.
- Improved rare-class segmentation.
- Reduced-band spectral acquisition.
- Quantization and embedded deployment.
- External dataset validation.
- Real-time conveyor-belt integration.