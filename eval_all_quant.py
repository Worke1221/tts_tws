# 10_evaluate_all_quant.py
import os, csv, time, torch
from torch.utils.data import DataLoader
from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from losses_tts import masked_mse
from quant_int import replace_linear_with_ptq
from quant_layers import replace_linear_with_ternary, replace_ternary_with_binary_tws


def state_size_mb(path): return os.path.getsize(path)/(1024*1024) if os.path.exists(path) else 0.0

def evaluate(model, loader, device):
    model.eval(); total_mel=total_dur=total_time=0.0; n=0
    with torch.no_grad():
        for batch in loader:
            text_ids=batch["text_ids"].to(device); duration=batch["duration"].to(device); text_mask=batch["text_mask"].to(device); mel=batch["mel"].to(device); mel_mask=batch["mel_mask"].to(device); mel_max_len=mel.size(1)
            if device=="cuda": torch.cuda.synchronize()
            t0=time.time(); mel_pred,dur_pred=model(text_ids,duration,mel_max_len,text_mask)
            if device=="cuda": torch.cuda.synchronize()
            total_time += time.time()-t0; total_mel += masked_mse(mel_pred,mel,mel_mask).item(); total_dur += masked_mse(dur_pred,duration,text_mask).item(); n += 1
    return total_mel/max(n,1), total_dur/max(n,1), total_time/max(n,1)

def build_fp32(config, device, path):
    ckpt=torch.load(path,map_location=device); model=FastSpeech2Acoustic(config,vocab_size=config.vocab_size).to(device); model.load_state_dict(ckpt["model"], strict=True); return model

def build_ptq(config, device, path, bits):
    model=FastSpeech2Acoustic(config,vocab_size=config.vocab_size).to(device); model=replace_linear_with_ptq(model,config,num_bits=bits).to(device); ckpt=torch.load(path,map_location=device); model.load_state_dict(ckpt["model"], strict=True); return model

def build_ternary(config, device, path):
    model=FastSpeech2Acoustic(config,vocab_size=config.vocab_size).to(device); model=replace_linear_with_ternary(model,config).to(device); ckpt=torch.load(path,map_location=device); model.load_state_dict(ckpt["model"], strict=True); return model

def build_binary(config, device, path):
    model=FastSpeech2Acoustic(config,vocab_size=config.vocab_size).to(device); model=replace_linear_with_ternary(model,config).to(device); model=replace_ternary_with_binary_tws(model,config).to(device); ckpt=torch.load(path,map_location=device); model.load_state_dict(ckpt["model"], strict=True); return model

def main():
    config=Config(); config.vocab_size=vocab_size(); device=config.device
    metadata=preprocess_libritts(config,split=config.SPLIT,max_utts=config.MAX_UTTS); dataset=LibriTTSDataset(metadata)
    loader=DataLoader(dataset,batch_size=config.batch_size,shuffle=False,collate_fn=collate_fn,num_workers=config.NUM_WORKERS)
    candidates=[
        ("FP32","fastspeech2_teacher_fp32.pth",lambda:build_fp32(config,device,"fastspeech2_teacher_fp32.pth"),"FP16/FP32 vocoder"),
        ("INT8 PTQ","fastspeech2_int8_ptq.pth",lambda:build_ptq(config,device,"fastspeech2_int8_ptq.pth",8),"FP16/FP32 vocoder"),
        ("INT4 PTQ","fastspeech2_int4_ptq.pth",lambda:build_ptq(config,device,"fastspeech2_int4_ptq.pth",4),"FP16/FP32 vocoder"),
        ("INT8 QAT","fastspeech2_int8_qat.pth",lambda:build_ptq(config,device,"fastspeech2_int8_qat.pth",8),"FP16/FP32 vocoder"),
        ("INT4 QAT","fastspeech2_int4_qat.pth",lambda:build_ptq(config,device,"fastspeech2_int4_qat.pth",4),"FP16/FP32 vocoder"),
        ("Ternary QAT","student_ternary_distilled.pth",lambda:build_ternary(config,device,"student_ternary_distilled.pth"),"FP16/FP32 vocoder"),
        ("Binary TWS QAT","fastspeech2_binary_final.pth",lambda:build_binary(config,device,"fastspeech2_binary_final.pth"),"FP16/FP32 vocoder"),]
    rows=[]
    for name,path,builder,vocoder in candidates:
        if not os.path.exists(path): print(f"[skip] missing {path}"); continue
        print(f"Evaluating {name}..."); model=builder(); mel_mse,dur_mse,sec=evaluate(model,loader,device)
        rows.append({"model":name,"checkpoint":path,"mel_mse":mel_mse,"duration_mse":dur_mse,"sec_per_batch":sec,"checkpoint_size_mb":state_size_mb(path),"vocoder":vocoder})
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    with open("tts_full_quant_comparison.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["model","checkpoint","mel_mse","duration_mse","sec_per_batch","checkpoint_size_mb","vocoder"]); writer.writeheader(); writer.writerows(rows)
    for r in rows: print(r)
    print("Saved: tts_full_quant_comparison.csv")
if __name__=="__main__": main()
