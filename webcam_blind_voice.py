
import numpy as np
import os
import urllib.request
import tarfile
import tensorflow.compat.v1 as tf
import zipfile
import time
import pytesseract
import torch
from torch.autograd import Variable as V
import models as models
from torchvision import transforms as trn
from torch.nn import functional as F
import pyttsx3
from collections import defaultdict
from io import StringIO
from matplotlib import pyplot as plt
from PIL import Image
import cv2
import threading
import queue

from utils import label_map_util
from utils import visualization_utils as vis_util

tf.disable_v2_behavior()

# Initialize speech engine
engine = pyttsx3.init()
last_speech_time = 0
speech_interval = 4  # seconds
last_detected_objects = set()

def speak(text):
    t = threading.Thread(target=lambda: engine.say(text) or engine.runAndWait())
    t.daemon = True
    t.start()


# Place these variables once at the top of your script (before the loop)
# last_detected_objects = set()
# last_speech_time = 0
# speech_interval = 5

# import threading, time, queue

# speech_queue = queue.Queue()
# last_speech_time = 0
# speech_interval = 4  # seconds

# def speech_worker():
#     while True:
#         text = speech_queue.get()
#         if text is None:  # exit signal
#             break
#         engine.say(text)
#         engine.runAndWait()
#         speech_queue.task_done()

# # start the speech thread once
# speech_thread = threading.Thread(target=speech_worker, daemon=True)
# speech_thread.start()

# def speak(text):
#     # Avoid queueing duplicate messages
#     if speech_queue.empty():
#         speech_queue.put(text)



# Tesseract OCR path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe'

# Model setup
MODEL_NAME = 'ssd_inception_v2_coco_2017_11_17'
MODEL_FILE = MODEL_NAME + '.tar.gz'
DOWNLOAD_BASE = 'http://download.tensorflow.org/models/object_detection/'

PATH_TO_CKPT = MODEL_NAME + '/frozen_inference_graph.pb'
# PATH_TO_LABELS = os.path.join('data', 'mscoco_label_map.pbtxt')
PATH_TO_LABELS = r'C:\Users\akash\Desktop\7project\models\research\object_detection\data\mscoco_label_map.pbtxt'

NUM_CLASSES = 90

# Download model if missing
if not os.path.exists(PATH_TO_CKPT):
    print('Downloading the model...')
    opener = urllib.request.URLopener()
    opener.retrieve(DOWNLOAD_BASE + MODEL_FILE, MODEL_FILE)
    tar_file = tarfile.open(MODEL_FILE)
    for file in tar_file.getmembers():
        file_name = os.path.basename(file.name)
        if 'frozen_inference_graph.pb' in file_name:
            tar_file.extract(file, os.getcwd())
    print('Download complete')
else:
    print('Model already exists')

# Load TensorFlow graph
detection_graph = tf.Graph()
with detection_graph.as_default():
    od_graph_def = tf.GraphDef()
    with tf.io.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
        serialized_graph = fid.read()
        od_graph_def.ParseFromString(serialized_graph)
        tf.import_graph_def(od_graph_def, name='')

# Load label map
label_map = label_map_util.load_labelmap(PATH_TO_LABELS)
categories = label_map_util.convert_label_map_to_categories(
    label_map, max_num_classes=NUM_CLASSES, use_display_name=True)
category_index = label_map_util.create_category_index(categories)

# Setup camera
cap = cv2.VideoCapture(0)
arch = 'resnet18'

with detection_graph.as_default():
    with tf.Session(graph=detection_graph) as sess:
        ret = True
        while ret:
            ret, image_np = cap.read()

            if cv2.waitKey(20) & 0xFF == ord('b'):
                cv2.imwrite('opencv.jpg', image_np)

                model_file = f'whole_{arch}_places365_python36.pth.tar'
                if not os.path.exists(model_file):
                    weight_url = 'http://places2.csail.mit.edu/models_places365/' + model_file
                    os.system('wget ' + weight_url)

                model = torch.load(model_file, map_location=torch.device('cpu'))
                model.eval()

                centre_crop = trn.Compose([
                    trn.Resize((256, 256)),
                    trn.CenterCrop(224),
                    trn.ToTensor(),
                    trn.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225])
                ])

                file_name = 'categories_places365.txt'
                if not os.path.exists(file_name):
                    synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
                    os.system('wget ' + synset_url)

                classes = []
                with open(file_name) as class_file:
                    for line in class_file:
                        classes.append(line.strip().split(' ')[0][3:])
                classes = tuple(classes)

                img = Image.open('opencv.jpg')
                with torch.no_grad():
                    input_img = V(centre_crop(img).unsqueeze(0))
                    logit = model.forward(input_img)
                    h_x = F.softmax(logit, 1).data.squeeze()
                    probs, idx = h_x.sort(0, True)

                print('POSSIBLE SCENES ARE:')
                engine.say("Possible scene may be")
                for i in range(5):
                    engine.say(classes[idx[i]])
                    print('{}'.format(classes[idx[i]]))
                engine.runAndWait()

            # Object detection
            image_np_expanded = np.expand_dims(image_np, axis=0)
            image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
            boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
            scores = detection_graph.get_tensor_by_name('detection_scores:0')
            classes = detection_graph.get_tensor_by_name('detection_classes:0')
            num_detections = detection_graph.get_tensor_by_name('num_detections:0')

            (boxes, scores, classes, num_detections) = sess.run(
                [boxes, scores, classes, num_detections],
                feed_dict={image_tensor: image_np_expanded})

            vis_util.visualize_boxes_and_labels_on_image_array(
                image_np,
                np.squeeze(boxes),
                np.squeeze(classes).astype(np.int32),
                np.squeeze(scores),
                category_index,
                use_normalized_coordinates=True,
                line_thickness=8
                )
            
            # Place the "speak detected objects" code here
            detected_objects = set()
            for i, score in enumerate(np.squeeze(scores)):
                if score > 0.5:
                    class_id = int(np.squeeze(classes)[i])
                    object_name = category_index[class_id]['name']
                    detected_objects.add(object_name)
                    
            current_time = time.time()
            

# 🔹 Speak every 5 seconds or when new objects appear 
            if detected_objects and (current_time - last_speech_time > speech_interval):
                speech = "I see " + ", ".join(detected_objects)
                print(speech)
                speak(speech)
                # speech_queue.put(speech)
                # engine.say(speech)
                # engine.runAndWait()
                # last_detected_objects = detected_objects
                last_speech_time = current_time

                

            if cv2.waitKey(2) & 0xFF == ord('r'):
                text = pytesseract.image_to_string(image_np)
                print(text)
                engine.say(text)
                engine.runAndWait()

            # Warnings for specific objects
            for i, b in enumerate(boxes[0]):
                if classes[0][i] in [3, 6, 8] and scores[0][i] >= 0.5:
                    mid_x = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    mid_y = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    apx_distance = round(((1 - (boxes[0][i][3] -
                                                boxes[0][i][1]))**4), 1)
                    cv2.putText(image_np, f'{apx_distance}',
                                (int(mid_x * 800), int(mid_y * 450)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2)
                    if apx_distance <= 0.5 and 0.3 < mid_x < 0.7:
                        cv2.putText(image_np, 'WARNING!!!', (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        print("Warning - Vehicles Approaching")
                        engine.say("Warning - Vehicles Approaching")
                        engine.runAndWait()

            cv2.imshow('Detection', cv2.resize(image_np, (1024, 768)))
            if cv2.waitKey(2) & 0xFF == ord('t'):
                cap.release()
                # speech_queue.put(None)
                # speech_thread.join()
                cv2.destroyAllWindows()
                
                break



