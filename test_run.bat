@echo off
echo ================================================================================
echo   LOCAL SANITY CHECK RUNNER FOR ISLES'26 CONTAINER (sub-r001s001 & sub-soop0468)
echo ================================================================================

if not exist test_data\input\images\t1-brain-mri (
    mkdir test_data\input\images\t1-brain-mri
)
if not exist test_data\output\images\stroke-lesion-segmentation (
    mkdir test_data\output\images\stroke-lesion-segmentation
)
if not exist test_data\output\images\lesion-probability-map (
    mkdir test_data\output\images\lesion-probability-map
)

echo [INFO] Running Docker container on local GPU/CPU...
docker run --rm --gpus all ^
    -v %CD%\test_data\input:/input ^
    -v %CD%\test_data\output:/output ^
    --memory=32g ^
    isles26_algorithm

echo.
echo ================================================================================
echo   SANITY CHECK RUN COMPLETED! Check test_data\output for generated maps.
echo ================================================================================
