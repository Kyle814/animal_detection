import os
import boto3
from ultralytics import YOLO

s3_client = boto3.client('s3')
sns_client = boto3.client('sns')

# Load the model weights (these will be baked into the Docker container)
model = YOLO('/var/task/yolov8n.pt') 

def lambda_handler(event, context):
    bucket = event['Records'][0]['s3']['bucket']['name']
    image_key = event['Records'][0]['s3']['object']['key']
    
    # AWS Lambda allows writing to the /tmp directory for processing
    local_path = f'/tmp/{image_key}'
    s3_client.download_file(bucket, image_key, local_path)
    
    # Run the object detection model
    results = model(local_path)
    
    detected_animals = set()
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]
            # Filter for standard YOLO COCO wildlife/animal classes
            if label in ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'bear', 'deer']:
                detected_animals.add(label)
    
    # Trigger the SNS text alert if a target is found
    if detected_animals:
        sns_client.publish(
            TopicArn=os.environ['SNS_TOPIC_ARN'],
            Message=f"🚨 Wildlife Alert! 🚨\nDetected: {', '.join(detected_animals)}",
            Subject="Backyard Wildlife Alert"
        )
        
    return {'statusCode': 200, 'body': 'Inference complete.'}