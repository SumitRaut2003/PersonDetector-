import os, io
import gradio as gr, uvicorn, torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image, ImageDraw, ImageOps
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(model_type='ultralytics', model_path=os.getenv('WEIGHTS','best.pt'),
    confidence_threshold=0.05, device='cuda:0' if torch.cuda.is_available() else 'cpu')

def detect(im):
    r = get_sliced_prediction(im, model, slice_height=640, slice_width=640, overlap_height_ratio=.2, overlap_width_ratio=.2,
        postprocess_type='NMS', postprocess_match_metric='IOU', postprocess_match_threshold=.5, verbose=0)
    return [{'box': [round(v) for v in p.bbox.to_xyxy()], 'confidence': round(float(p.score.value),3)} for p in r.object_prediction_list]

def draw(state, conf):
    if not state: return None, 'Upload a photo', []
    im, dets = state
    keep = sorted([d for d in dets if d['confidence'] >= conf], key=lambda d: -d['confidence'])
    out, crops = im.copy(), []
    pen, w = ImageDraw.Draw(out), max(2, im.width//500)
    for i,d in enumerate(keep,1):
        x1,y1,x2,y2 = d['box']
        pen.rectangle(d['box'], outline='red', width=w)
        pen.text((x1, max(0,y1-w*7)), f"{i}: {d['confidence']:.2f}", fill='red', font_size=w*6)
        c = im.crop((max(0,x1-40), max(0,y1-40), min(im.width,x2+40), min(im.height,y2+40)))
        k = 300/max(c.size)
        crops.append((c.resize((int(c.width*k), int(c.height*k))), f"#{i} conf {d['confidence']:.2f}"))
    return out, f'People found: {len(keep)}', crops

def upload(im, conf):
    if im is None: return None, None, 'Upload a photo', []
    im = ImageOps.exif_transpose(im).convert('RGB')
    state = (im, detect(im))
    return (state, *draw(state, conf))

with gr.Blocks(title='Search and Rescue Person Detection') as demo:
    gr.Markdown('# Search and Rescue Person Detection')
    state = gr.State()
    inp = gr.Image(type='pil', label='Drone photo')
    conf = gr.Slider(0.05, 0.9, value=float(os.getenv('CONF','0.15')), step=0.05, label='Confidence threshold')
    btn = gr.Button('Find people', variant='primary')
    count = gr.Textbox(label='Count')
    out = gr.Image(label='Detections')
    gal = gr.Gallery(label='Zoomed detections', columns=5)
    btn.click(upload, [inp, conf], [state, out, count, gal])
    conf.release(draw, [state, conf], [out, count, gal])

api = FastAPI()
@api.post('/predict')
def predict(file: UploadFile = File(...), conf: float = float(os.getenv('CONF','0.15'))):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(file.file.read()))).convert('RGB')
    dets = [d for d in detect(im) if d['confidence'] >= max(conf, 0.05)]
    return {'count': len(dets), 'detections': dets}

app = gr.mount_gradio_app(api, demo, path='/')
if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=7860)
