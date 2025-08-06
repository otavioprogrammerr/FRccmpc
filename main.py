import cv2
import os
import numpy as np
import time
import serial
import serial.tools.list_ports
from datetime import datetime, time as timeobj
from openpyxl import Workbook, load_workbook
import customtkinter as ctk
from tkinter import messagebox
from PIL import Image, ImageTk

script_dir = os.path.dirname(os.path.abspath(__file__))
caminho_icon = os.path.join(script_dir, "icon.png")
caminho_registro = os.path.join(script_dir, "registro_atrasos.xlsx")
pasta_rostos = os.path.join(script_dir, "rostos_salvos")

def capturar_rostos(nome, turno, turma):
    pasta = os.path.join(pasta_rostos, nome)
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "turno.txt"), 'w') as f:
        f.write(turno)
    with open(os.path.join(pasta, "turma.txt"), 'w') as f:
        f.write(turma)

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    contador = 0
    tempo_inicio = time.time()
    max_fotos = 100

    while time.time() - tempo_inicio < 5:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            rosto = gray[y:y + h, x:x + w]
            cv2.imwrite(f"{pasta}/{contador}.jpg", rosto)
            contador += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Fotos: {contador}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if contador >= max_fotos:
                break
        tempo_restante = max(0, 5 - int(time.time() - tempo_inicio))
        cv2.putText(frame, f"Tempo restante: {tempo_restante}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Capturando Rosto", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

def treinar_reconhecedor():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    nomes = []
    ids = []
    imagens = []
    turnos_map = {}
    turmas_map = {}
    pasta = pasta_rostos
    atual_id = 0
    for nome in os.listdir(pasta):
        caminho = os.path.join(pasta, nome)
        if not os.path.isdir(caminho):
            continue
        turno_path = os.path.join(caminho, "turno.txt")
        turma_path = os.path.join(caminho, "turma.txt")
        turno = open(turno_path).read().strip() if os.path.exists(turno_path) else "?"
        turma = open(turma_path).read().strip() if os.path.exists(turma_path) else "?"
        for arquivo in os.listdir(caminho):
            if arquivo.endswith(".jpg"):
                img_path = os.path.join(caminho, arquivo)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                imagens.append(img)
                ids.append(atual_id)
        nomes.append(nome)
        turnos_map[nome] = turno
        turmas_map[nome] = turma
        atual_id += 1
    if len(imagens) == 0:
        raise Exception("Nenhum rosto encontrado para treinamento.")
    recognizer.train(imagens, np.array(ids))
    return recognizer, nomes, turnos_map, turmas_map

def monitorar(recognizer, nomes, turnos_map, turmas_map):
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    porta_serial = None
    for porta in serial.tools.list_ports.comports():
        if "Arduino" in porta.description or "ttyUSB" in porta.device:
            porta_serial = porta.device
            break
    arduino = serial.Serial(porta_serial, 9600, timeout=1) if porta_serial else None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in faces:
            rosto = gray[y:y+h, x:x+w]
            id_, confianca = recognizer.predict(rosto)
            if confianca < 80:
                nome = nomes[id_]
                print(f"[INFO] Rosto reconhecido: {nome} (confiança: {confianca:.2f})")
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, nome, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                turno = turnos_map[nome]
                turma = turmas_map[nome]
                agora = datetime.now()
                if turno == "manha":
                    limite = datetime.combine(agora.date(), timeobj(7, 10))
                    fim = datetime.combine(agora.date(), timeobj(12, 30))
                elif turno == "tarde":
                    limite = datetime.combine(agora.date(), timeobj(13, 10))
                    fim = datetime.combine(agora.date(), timeobj(18, 30))
                else:
                    limite = datetime.combine(agora.date(), timeobj(0, 0))
                    fim = datetime.combine(agora.date(), timeobj(23, 59))
                if limite <= agora <= fim:
                    data = agora.strftime("%d-%m-%Y")
                    hora = agora.strftime("%H:%M:%S")
                    arquivo = caminho_registro
                    if not os.path.exists(arquivo):
                        wb = Workbook()
                        wb.remove(wb.active)
                        wb.save(arquivo)
                    wb = load_workbook(arquivo)
                    aba = wb[turma] if turma in wb.sheetnames else wb.create_sheet(turma)
                    linhas = list(aba.iter_rows(values_only=True))
                    dias_pessoa = [(linha[0], linha[1]) for linha in linhas if linha and linha[0] == nome]
                    if (nome, data) not in dias_pessoa:
                        aba.append([nome, data, hora])
                        wb.save(arquivo)
                        print(f"[REGISTRO] {nome} registrado às {hora} em {data}")
                    else:
                        print(f"[INFO] {nome} já registrado em {hora}")
                if arduino:
                    arduino.write(b'K')
            else:
                if arduino:
                    arduino.write(b'D')
        cv2.imshow("Reconhecimento", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    if arduino:
        arduino.close()

def iniciar_interface():
    def carregar_turmas():
        if os.path.exists(caminho_registro):
            wb = load_workbook(caminho_registro)
            return [sheet.title for sheet in wb.worksheets if sheet.title != "Sheet"]
        return []

    turmas = carregar_turmas() or ["6A"]
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("green")

    app = ctk.CTk()
    app.attributes("-fullscreen", True)
    app.title("Sistema de Atrasos CCM Olavo Bilac")
    app.bind("<Escape>", lambda e: app.attributes("-fullscreen", False))

    try:
        imagem_icon = Image.open(caminho_icon)
        imagem_icon.thumbnail((2400, 1800))
        img_tk = ImageTk.PhotoImage(imagem_icon)
        bg_label = ctk.CTkLabel(app, image=img_tk, text="")
        bg_label.image = img_tk
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    except Exception:
        print(f"[AVISO] {caminho_icon} não encontrado.")

    frame = ctk.CTkFrame(app, fg_color="#002200", corner_radius=10)
    frame.place(relx=0.5, rely=0.5, anchor="center")

    titulo = ctk.CTkLabel(frame, text="Cadastro de Pessoa", font=("Arial", 20), text_color="#00ff00")
    titulo.pack(pady=10)

    entrada_nome = ctk.CTkEntry(frame, placeholder_text="Nome")
    entrada_nome.pack(pady=5)

    turno_opcao = ctk.CTkOptionMenu(frame, values=["manha", "tarde", "test"])
    turno_opcao.pack(pady=5)
    turno_opcao.set("manha")

    turma_opcao = ctk.CTkOptionMenu(frame, values=turmas)
    turma_opcao.pack(pady=5)
    turma_opcao.set("6A")

    def cadastrar():
        nome = entrada_nome.get().strip()
        turno = turno_opcao.get().strip()
        turma = turma_opcao.get().strip()
        if not nome or not turno or not turma:
            messagebox.showerror("Erro", "Preencha todos os campos!")
            return
        caminho_pessoa = os.path.join(pasta_rostos, nome)
        if os.path.exists(caminho_pessoa):
            messagebox.showerror("Erro", f"A pessoa '{nome}' já está cadastrada!")
            return
        capturar_rostos(nome, turno, turma)
        messagebox.showinfo("Sucesso", f"Captura de {nome} finalizada.")

    def iniciar():
        try:
            rec, nomes, turnos_map, turmas_map = treinar_reconhecedor()
            monitorar(rec, nomes, turnos_map, turmas_map)
        except Exception as e:
            messagebox.showerror("Erro", str(e))

    def listar_cadastrados():
        janela = ctk.CTkToplevel()
        janela.title("Ver Turmas")
        janela.geometry("600x600")

        frame_topo = ctk.CTkFrame(janela)
        frame_topo.pack(fill="x", pady=5)

        frame_botoes = ctk.CTkFrame(janela)
        frame_botoes.pack(pady=10)

        texto = ctk.CTkTextbox(janela, wrap="word")
        texto.pack(expand=True, fill="both", padx=10, pady=10)

        def abrir_edicao_turmas():
            edicao = ctk.CTkToplevel(janela)
            edicao.title("Editar Turmas")
            edicao.geometry("400x300")

            entrada_nova = ctk.CTkEntry(edicao, placeholder_text="Nova Turma")
            entrada_nova.pack(pady=10)

            combo_turmas = ctk.CTkComboBox(edicao, values=carregar_turmas())
            combo_turmas.pack(pady=10)

            def atualizar():
                novas = carregar_turmas()
                turma_opcao.configure(values=novas)
                combo_turmas.configure(values=novas)
                if novas:
                    turma_opcao.set(novas[0])
                    combo_turmas.set(novas[0])

            def adicionar():
                nova = entrada_nova.get().strip()
                if not nova:
                    return
                if os.path.exists(caminho_registro):
                    wb = load_workbook(caminho_registro)
                    if nova not in wb.sheetnames:
                        wb.create_sheet(nova)
                        wb.save(caminho_registro)
                        atualizar()
                        messagebox.showinfo("Sucesso", f"Turma '{nova}' adicionada.")

            def remover():
                turma = combo_turmas.get().strip()
                if os.path.exists(caminho_registro):
                    wb = load_workbook(caminho_registro)
                    if turma in wb.sheetnames:
                        wb.remove(wb[turma])
                        wb.save(caminho_registro)
                        atualizar()
                        messagebox.showinfo("Sucesso", f"Turma '{turma}' removida.")

            ctk.CTkButton(edicao, text="Adicionar", command=adicionar).pack(pady=5)
            ctk.CTkButton(edicao, text="Remover Selecionada", command=remover).pack(pady=5)

        ctk.CTkButton(frame_topo, text="Editar Turmas", command=abrir_edicao_turmas).pack(side="right", padx=10)
        def limpar_registros():
            def confirmar():
                senha = entrada_senha.get().strip()
                if senha != "olavo":
                    messagebox.showerror("Erro", "Senha incorreta.")
                    popup.destroy()
                    return
                if not os.path.exists(caminho_registro):
                    messagebox.showinfo("Aviso", "Nenhum registro encontrado.")
                    popup.destroy()
                    return
                wb = load_workbook(caminho_registro)
                for aba in wb.worksheets:
                    if aba.title != "Sheet":
                        aba.delete_rows(1, aba.max_row)
                wb.save(caminho_registro)
                messagebox.showinfo("Sucesso", "Registros de atrasos foram apagados.")
                popup.destroy()

            popup = ctk.CTkToplevel(janela)
            popup.title("Confirmação de Senha")
            popup.geometry("300x150")

            ctk.CTkLabel(popup, text="Digite a senha para limpar registros:").pack(pady=10)
            entrada_senha = ctk.CTkEntry(popup, show="*")
            entrada_senha.pack(pady=5)
            ctk.CTkButton(popup, text="Confirmar", command=confirmar).pack(pady=10)

        ctk.CTkButton(frame_topo, text="Limpar Registros", command=limpar_registros).pack(side="left", padx=10)


        pasta_base = pasta_rostos
        dados_por_turma = {}
        if os.path.exists(pasta_base):
            for nome in os.listdir(pasta_base):
                caminho = os.path.join(pasta_base, nome)
                if not os.path.isdir(caminho):
                    continue
                turma_path = os.path.join(caminho, "turma.txt")
                turno_path = os.path.join(caminho, "turno.txt")
                turno = open(turno_path).read().strip() if os.path.exists(turno_path) else "?"
                turma = open(turma_path).read().strip() if os.path.exists(turma_path) else "?"
                if turma not in dados_por_turma:
                    dados_por_turma[turma] = []
                dados_por_turma[turma].append((nome, turno))

        def mostrar_alunos(turma):
            texto.delete("1.0", "end")
            alunos = dados_por_turma.get(turma, [])
            if not alunos:
                texto.insert("end", f"Nenhum aluno na turma {turma}.")
            else:
                for nome, turno in alunos:
                    total_atrasos = 0
                    total_segundos_atraso = 0
                    if os.path.exists(caminho_registro):
                        wb = load_workbook(caminho_registro)
                        if turma in wb.sheetnames:
                            aba = wb[turma]
                            for row in aba.iter_rows(values_only=True):
                                if row and row[0] == nome:
                                    data_str, hora_str = row[1], row[2]
                                    try:
                                        data = datetime.strptime(data_str, "%d-%m-%Y")
                                        hora = datetime.strptime(hora_str, "%H:%M:%S").time()
                                        dt_chegada = datetime.combine(data, hora)
                                        if turno == "manha":
                                            limite = datetime.combine(data, timeobj(7, 10))
                                        elif turno == "tarde":
                                            limite = datetime.combine(data, timeobj(13, 10))
                                        else:
                                            limite = datetime.combine(data, timeobj(0, 0))
                                        if dt_chegada > limite:
                                            atraso = (dt_chegada - limite).total_seconds()
                                            total_atrasos += 1
                                            total_segundos_atraso += atraso
                                    except Exception as e:
                                        print(f"[ERRO] Erro ao processar horário de {nome}: {e}")
                    minutos = int(total_segundos_atraso // 60)
                    segundos = int(total_segundos_atraso % 60)
                    texto.insert("end", f"Nome: {nome}\n")
                    texto.insert("end", f"Turno: {turno}\n")
                    texto.insert("end", f"Atrasos: {total_atrasos} vez(es)\n")
                    texto.insert("end", f"Tempo total de atraso: {minutos} min {segundos} s\n\n")

        for turma in sorted(dados_por_turma.keys()):
            ctk.CTkButton(frame_botoes, text=turma, command=lambda t=turma: mostrar_alunos(t)).pack(side="left", padx=5)

    ctk.CTkButton(frame, text="Cadastrar Pessoa", command=cadastrar).pack(pady=10)
    ctk.CTkButton(frame, text="Iniciar Reconhecimento", command=iniciar).pack(pady=10)
    ctk.CTkButton(frame, text="Ver Cadastrados", command=listar_cadastrados).pack(pady=10)

    assinatura = ctk.CTkLabel(app, text="By Otávio Ruth from CCM Olavo Bilac", font=("Arial", 10), text_color="#008800")
    assinatura.place(relx=0.99, rely=0.98, anchor="se")

    app.mainloop()

if __name__ == "__main__":
    try:
        iniciar_interface()
    except Exception as erro:
        print(f"[ERRO] {erro}")
