# Force Docker to build an x86_64 container to match AWS Lambda defaults.
# python:3.12 runs on Amazon Linux 2023. (The 3.11 image is Amazon Linux 2, which reached
# end of life in June 2026 and is too old for current prebuilt wheels like Pillow.)
FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.12

# Lambda's filesystem is read-only except /tmp; ultralytics writes its settings here.
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics

# STEP 1: Upgrade pip. Every dependency ships prebuilt wheels for this base, so no compilers needed.
RUN pip install --no-cache-dir --upgrade pip

# STEP 2: Install CPU-only PyTorch. Using --index-url (not --extra-index-url) guarantees
# pip can't grab the multi-GB CUDA build from PyPI, keeping the image small and cold starts fast.
RUN pip install --no-cache-dir "numpy<2.0.0" torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# STEP 3: Install the rest of the dependencies with NumPy locked below 2.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# STEP 4: ultralytics pulls in the GUI build of OpenCV, which needs libGL (missing on Lambda).
# Swap it for the headless build.
RUN pip uninstall -y opencv-python opencv-python-headless \
    && pip install --no-cache-dir "numpy<2.0.0" opencv-python-headless

# Copy the inference script and the model weights
COPY app.py ${LAMBDA_TASK_ROOT}
COPY yolov8n.pt ${LAMBDA_TASK_ROOT}

# Tell AWS Lambda to execute the lambda_handler function
CMD [ "app.lambda_handler" ]
