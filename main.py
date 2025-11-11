import cv2
import numpy as np
import os
from glob import glob
import pandas as pd 
from skimage.metrics import structural_similarity as ssim 

# ----------------------------------------------------
#               FUNÇÕES DE MÉTRICA
# ----------------------------------------------------

def calcular_psnr(img1, img2):
    """Calcula o Peak Signal-to-Noise Ratio (PSNR) entre duas imagens."""
    if img1.shape != img2.shape:
        return np.nan 

    img1 = np.asarray(img1, dtype=np.uint8)
    img2 = np.asarray(img2, dtype=np.uint8)
    
    mse = np.mean((img1 - img2) ** 2)
    
    if mse == 0:
        return 100.0 
        
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def calcular_ssim(img1, img2):
    """Calcula o Structural Similarity Index Measure (SSIM) entre duas imagens."""
    if img1.shape != img2.shape:
        return np.nan 

    img1 = np.asarray(img1, dtype=np.uint8)
    img2 = np.asarray(img2, dtype=np.uint8)
    
    
    score = ssim(img1, img2, data_range=255)
    
    return score

# ----------------------------------------------------
#               FUNÇÕES DE PROCESSAMENTO
# ----------------------------------------------------

def preprocessar_imagem(caminho_imagem):
   
    img = cv2.imread(caminho_imagem)
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {caminho_imagem}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    return img, gray, denoised

def binarizacao_media(gray):
  
    max_val = np.max(gray).astype(np.int16)
    min_val = np.min(gray).astype(np.int16)
    
 
    limiar = (max_val + min_val) // 2 
    
  
    _, binary = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY)
    return binary

def binarizacao_otsu(gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def binarizacao_porcentagem_preto(gray, percentual=0.4):
    hist, _ = np.histogram(gray.flatten(), 256, [0,256])
    total_pixels = gray.size
    limite_pixels = total_pixels * percentual
    soma = 0
    for i, v in enumerate(hist):
        soma += v
        if soma >= limite_pixels:
            _, binary = cv2.threshold(gray, i, 255, cv2.THRESH_BINARY)
            return binary
    return gray

def binarizacao_dois_picos(gray):
    hist = cv2.calcHist([gray],[0],None,[256],[0,256]).ravel()
    pico1 = np.argmax(hist)
    indices = np.arange(256)
    pico2 = np.argmax(((indices - pico1)**2) * hist)
    if pico1 > pico2:
        pico1, pico2 = pico2, pico1
    limiar = np.argmin(hist[pico1:pico2]) + pico1
    _, binary = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY)
    return binary

def binarizacao_niblack(gray, k=-0.2, window_size=25):
    mean = cv2.boxFilter(gray, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    sqmean = cv2.sqrBoxFilter(gray, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    variance = sqmean - mean**2
    stddev = cv2.sqrt(variance)
    thresh = mean + k * stddev
    binary = (gray > thresh).astype(np.uint8) * 255
    return binary

def binarizacao_sauvola(gray, k=0.5, window_size=25, R=128):
    mean = cv2.boxFilter(gray, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    sqmean = cv2.sqrBoxFilter(gray, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    variance = sqmean - mean**2
    stddev = cv2.sqrt(variance)
    thresh = mean * (1 + k*((stddev/R)-1))
    binary = (gray > thresh).astype(np.uint8) * 255
    return binary

def binarizacao_white_rohrer(gray, k=1.0, window_size=25):
    mean = cv2.boxFilter(gray, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    binary = (gray * k < mean).astype(np.uint8) * 255
    return binary
# ----------------------------------------------------

def processar_pasta(pasta_entrada, pasta_saida="resultados", pasta_gt=None):
    
    metodos = {
        "media": binarizacao_media,
        "otsu": binarizacao_otsu,
        "porcentagem_preto": binarizacao_porcentagem_preto,
        "dois_picos": binarizacao_dois_picos,
        "niblack": binarizacao_niblack,
        "sauvola": binarizacao_sauvola,
        "white_rohrer": binarizacao_white_rohrer
    }
    
    resultados_metrica = []

    for metodo in metodos.keys():
        os.makedirs(os.path.join(pasta_saida, metodo), exist_ok=True)
        
    formatos = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    arquivos = []
    for f in formatos:
        arquivos.extend(glob(os.path.join(pasta_entrada, f)))

    if not arquivos:
        print("Nenhuma imagem encontrada na pasta de entrada.")
        return

    print(f"Processando {len(arquivos)} imagens...")

    for caminho in arquivos:
        nome_completo = os.path.basename(caminho)
        nome = nome_completo.split(".")[0] 

        try:
            _, _, filtrada = preprocessar_imagem(caminho)
            
        
            gt_binaria = None
            if pasta_gt:
                gt_found = False
                suffixes = ['', '_gt'] 
                extensions = ['.png', '.bmp', '.jpg', '.tif'] 
                
                for suffix in suffixes:
                    for ext in extensions:
                        caminho_gt = os.path.join(pasta_gt, f"{nome}{suffix}{ext}") 
                        
                        if os.path.exists(caminho_gt):
                            gt_binaria = cv2.imread(caminho_gt, cv2.IMREAD_GRAYSCALE)
                            gt_found = True
                            break
                    if gt_found:
                        break
                
                if not gt_found or gt_binaria is None:
                    print(f"Aviso: Ground Truth não encontrado para {nome_completo}. SSIM/PSNR será NaN.")

            
            for metodo, func in metodos.items():
                try:
                    resultado = func(filtrada)
                    saida = os.path.join(pasta_saida, metodo, f"{nome}_{metodo}.png")
                    cv2.imwrite(saida, resultado)
                    
                    psnr_valor = np.nan
                    ssim_valor = np.nan 

                    
                    if gt_binaria is not None and resultado.shape == gt_binaria.shape:
                        psnr_valor = calcular_psnr(resultado, gt_binaria)
                        ssim_valor = calcular_ssim(resultado, gt_binaria) 

                    resultados_metrica.append({
                        "Imagem": nome,
                        "Metodo": metodo,
                        "PSNR": psnr_valor,
                        "SSIM": ssim_valor 
                    })
                    
                except Exception as e:
                    print(f"Erro ao processar {nome} com {metodo}: {e}")

        except Exception as e:
            print(f"Erro no pré-processamento de {nome}: {e}")

   
    if resultados_metrica and pasta_gt:
        df = pd.DataFrame(resultados_metrica)
        csv_path = os.path.join(pasta_saida, "analise_comparativa_psnr_ssim.csv") 
        df.to_csv(csv_path, index=False)
        print(f"\n Análise comparativa (PSNR/SSIM) salva em: {csv_path}")
    
    print(" Processamento concluído!")

# ---------- Exemplo de uso ----------
if __name__ == "__main__":
    
    processar_pasta(pasta_entrada="imagens", pasta_gt="ground_truth")