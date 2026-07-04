#to run:
#uvicorn app:app --reload
#fast api 
from fastapi import FastAPI, Request
from pydantic import BaseModel #validate the request 
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #ui
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

#intialise fastapi app
app  = FastAPI(title="Text Summariser App", description="Text Summarisation using T5", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

#load model & tokenizer
#model and tokenizer already saved in "saved summary model"
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer =  T5Tokenizer.from_pretrained("./saved_summary_model")

#device 
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
model.to(device)

#templating
templates = Jinja2Templates(directory=".")

#input schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text): 
    text = re.sub(r"\r\n", " ", text) #lines
    text = re.sub(r"\s+", " ", text) #spaces
    text = re.sub(r"<,*?>", " ", text) #html tags 
    text = text.strip().lower()
    return text 
    

def summarize_dialogue(dialogue: str) -> str:
  dialogue = clean_data(dialogue) #clean
  
  #tokenize
  inputs = tokenizer(
      dialogue,
      padding="max_length",
      max_length=512,
      truncation=True, 
      return_tensors="pt"

  ).to(device)

  #generate the summaryt -> in the form of token ids 
  model.to(device)
  targets = model.generate(
      input_ids=inputs["input_ids"],
      attention_mask=inputs["attention_mask"],
      max_length = 150,
      num_beams=4, #compare 4 different summary sequences and generate best one 
      early_stopping=True 
  )

  #token ids convert to summary => decoding output
  summary = tokenizer.decode(targets[0], skip_special_tokens=True ) #EOS, SEP
  return summary


#API Endpoints
@app.post("/summarise/")
async def summarise(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary} 

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )