# Animal-Recognition-using-CNN

# Animal Recognition using CNN

I built this project to classify images across **90 animal categories** using a CNN in TensorFlow/Keras, then wrapped it in a Streamlit app so anyone can upload a photo and test it.

## What's Inside
- **Model:** MobileNetV2 (ImageNet weights) with data augmentation and `preprocess_input` baked into the graph.
- **Training:** 80/20 train/validation split on the 90-Class Animal Image Dataset (`iamsouravbanerjee`), trained in two stages—5 warm-up epochs with the backbone frozen, then fine-tuning roughly the top 40 layers at a lower learning rate.
- **Results:** Hit about **88% validation accuracy**. In quick checks, it got `elephant2.jpg` at **99.02% elephant** in Colab and an eagle test photo at **57.04% Eagle** (with `Crow` at 30.36%) in the local Streamlit app.
- **App:** `app.py` loads `best_animal_model.keras` and `class_names.json` and shows the top 3 predictions with confidence bars.

## Repo Layout
```text
├── app.py
├── requirements.txt
├── best_animal_model.keras
├── class_names.json
├── animal_recognition_cnn.ipynb   # Colab training notebook (optional)
└── README.md
```


Running It Locally
Bash
pip install -r requirements.txt
streamlit run app.py


<img width="1212" height="421" alt="image" src="https://github.com/user-attachments/assets/4d367083-63f0-4ee3-80da-110dcd48d389" />

<img width="1275" height="502" alt="image" src="https://github.com/user-attachments/assets/b6566e8f-e1bd-4c3d-95ae-98e0b082fa73" />



