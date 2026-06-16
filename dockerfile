# Force Docker to build an x86_64 container to match AWS Lambda defaults
# Force Docker to build an x86_64 container to match AWS Lambda defaults
FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.11

# STEP 1: Install C/C++ Compilers natively
RUN yum install -y gcc gcc-c++ make

# STEP 2: Upgrade pip
RUN pip install --upgrade pip

# STEP 3: Lock all dependencies on a single line so pip cannot upgrade NumPy behind our backs
RUN pip install "numpy<2.0.0" "scipy<1.14.0" torch torchvision ultralytics boto3 opencv-python-headless --extra-index-url https://download.pytorch.org/whl/cpu

# Copy the inference script and the model weights
COPY app.py ${LAMBDA_TASK_ROOT}
COPY yolov8n.pt ${LAMBDA_TASK_ROOT}

# Tell AWS Lambda to execute the lambda_handler function
CMD [ "app.lambda_handler" ]