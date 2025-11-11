import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def analisar_e_plotar_psnr_ssim(caminho_csv="resultados/analise_comparativa_psnr_ssim.csv"):
    """
    Carrega o CSV, calcula a PSNR e SSIM Média por método
    e gera dois gráficos de barras lado a lado para comparação final.
    """
    if not os.path.exists(caminho_csv):
        print(f"ERRO: Arquivo CSV não encontrado no caminho: {caminho_csv}")
        print("Certifique-se de que o arquivo 'analise_comparativa_psnr_ssim.csv' está na pasta 'resultados'.")
        return

 
    try:
        df = pd.read_csv(caminho_csv)
    except Exception as e:
        print(f"Erro ao carregar o CSV. Verifique a codificação ou o delimitador: {e}")
        return

 
    df['PSNR'] = pd.to_numeric(df['PSNR'], errors='coerce')
    df['SSIM'] = pd.to_numeric(df['SSIM'], errors='coerce')



    medias = df.groupby('Metodo')[['PSNR', 'SSIM']].mean().sort_values(by='PSNR', ascending=False)
    
  
    metodos = medias.index
    psnr_values = medias['PSNR'].values
    ssim_values = medias['SSIM'].values

    print("--- PSNR e SSIM Média por Algoritmo ---")
    print(medias.to_string(float_format="%.4f"))
    print("-" * 38)
    
  
    fig, axes = plt.subplots(1, 2, figsize=(16, 6)) 
    
    bar_width = 0.7 

    ax1 = axes[0]
    barras_psnr = ax1.bar(metodos, psnr_values, width=bar_width, color='#1f77b4') # Azul
    
   
    barras_psnr[0].set_color('#2ca02c') # Verde
    
    for bar in barras_psnr:
        yval = bar.get_height()
        
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, 
                 f'{yval:.2f} dB', ha='center', va='bottom', fontsize=8)

    ax1.set_title('A. Desempenho Quantitativo (PSNR Média)', fontsize=14)
    ax1.set_ylabel('PSNR Média (dB)', fontsize=11)
    ax1.set_xlabel('Método de Binarização', fontsize=11)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', linestyle='--', alpha=0.6)


  
    ax2 = axes[1]
    
   
    ssim_ordenado = medias.sort_values(by='SSIM', ascending=False)
    ssim_metodos = ssim_ordenado.index
    ssim_valores = ssim_ordenado['SSIM'].values
    
    barras_ssim = ax2.bar(ssim_metodos, ssim_valores, width=bar_width, color='#ff7f0e') # Laranja
    
   
    barras_ssim[0].set_color('#2ca02c') # Verde
    
    for bar in barras_ssim:
        yval = bar.get_height()
       
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.001, 
                 f'{yval:.3f}', ha='center', va='bottom', fontsize=8)

    ax2.set_title('B. Semelhança Estrutural (SSIM Média)', fontsize=14)
    ax2.set_ylabel('SSIM Média (0 a 1)', fontsize=11)
    ax2.set_xlabel('Método de Binarização', fontsize=11)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', linestyle='--', alpha=0.6)
    
    
   
    plt.suptitle('Análise Comparativa de Algoritmos de Binarização (PSNR vs. SSIM)', fontsize=16, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.98]) 
    
    saida_grafico = 'analise_psnr_ssim_comparativa.png'
    plt.savefig(saida_grafico, bbox_inches='tight')
    plt.show()
    print(f"\n Gráfico comparativo salvo como '{saida_grafico}' e exibido.")

# --- Execução Principal ---
if __name__ == "__main__":
    analisar_e_plotar_psnr_ssim(caminho_csv="resultados/analise_comparativa_psnr_ssim.csv")