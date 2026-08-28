@echo off
echo ================================================================================
echo   BUILDING AND EXPORTING ISLES'26 GRAND CHALLENGE DOCKER CONTAINER
echo ================================================================================

docker build -t isles26_algorithm .

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker build failed! Please check Docker Desktop service.
    exit /b %ERRORLEVEL%
)

echo.
echo [INFO] Saving Docker image to compressed tar archive for Grand Challenge...
docker save isles26_algorithm | gzip -c > isles26_algorithm_submission.tar.gz

echo.
echo ================================================================================
echo   SUCCESS! Package exported to: isles26_algorithm_submission.tar.gz
echo   Upload this file to: https://isles-26.grand-challenge.org/
echo ================================================================================
