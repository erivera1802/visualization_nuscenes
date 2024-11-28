# Use an official ROS 2 runtime as a parent image
FROM python:3.10

# Set the working directory to /app
WORKDIR /app
RUN apt-get update && apt-get install ffmpeg libsm6 libxext6  -y
COPY . /app
# Install Python dependencies
RUN pip3 install -r requirements.txt

