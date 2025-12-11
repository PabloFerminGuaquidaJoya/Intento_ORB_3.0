import cv2
import numpy as np
import json
import os
from datetime import datetime
import pickle
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from PIL import Image, ImageTk
import threading

class ORBObjectRecognition:
    def __init__(self, storage_path="objetos_almacenados"):
        self.storage_path = storage_path
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)
        
        self.objects = self.load_objects()
        self.angles = ['Frontal', 'Trasero', 'Lateral_Izq', 'Lateral_Der', 'Superior', 'Inferior']
    
    def extract_orb_features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def compare_features(self, descriptors1, descriptors2):
        if descriptors1 is None or descriptors2 is None:
            return 0.0
        
        try:
            matches = self.bf.match(descriptors1, descriptors2)
            good_matches = [m for m in matches if m.distance < 50]
            total_features = max(len(descriptors1), len(descriptors2))
            similarity = (len(good_matches) / total_features) * 100
            return similarity
        except:
            return 0.0
    
    def check_duplicate(self, new_descriptors):
        if not self.objects:
            return False, None, 0.0
        
        best_similarity = 0.0
        best_match = None
        new_desc_combined = np.vstack(new_descriptors) if new_descriptors else None
        
        for obj in self.objects:
            saved_desc = obj.get('descriptors_combined')
            if saved_desc is not None and new_desc_combined is not None:
                similarity = self.compare_features(new_desc_combined, saved_desc)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = obj
        
        is_duplicate = best_similarity > 70.0
        return is_duplicate, best_match, best_similarity
    
    def save_object(self, object_info, images, features):
        keypoints_list, descriptors_list = features
        
        is_duplicate, match, similarity = self.check_duplicate(descriptors_list)
        
        if is_duplicate:
            return False, f"Objeto similar encontrado: {match['nombre']} (Similitud: {similarity:.2f}%)"
        
        object_id = object_info['id']
        object_dir = os.path.join(self.storage_path, object_id)
        
        if not os.path.exists(object_dir):
            os.makedirs(object_dir)
        
        image_files = []
        for img_data in images:
            angle = img_data['angle']
            frame = img_data['frame']
            filename = f"{object_id}_{angle}.jpg"
            filepath = os.path.join(object_dir, filename)
            cv2.imwrite(filepath, frame)
            image_files.append({'angle': angle, 'filename': filename})
        
        descriptors_combined = np.vstack(descriptors_list) if descriptors_list else None
        
        json_data = {
            'id': object_info['id'],
            'nombre': object_info['nombre'],
            'tipo': object_info['tipo'],
            'categoria': object_info['categoria'],
            'descripcion': object_info['descripcion'],
            'ubicacion': object_info['ubicacion'],
            'cantidad': object_info['cantidad'],
            'estado': object_info['estado'],
            'equipoId': object_info['equipoId'],
            'timestamp': datetime.now().isoformat(),
            'feature_count': sum([len(kp) for kp in keypoints_list]),
            'images': image_files
        }
        
        json_path = os.path.join(object_dir, f"{object_id}_metadata.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        features_path = os.path.join(object_dir, f"{object_id}_features.pkl")
        with open(features_path, 'wb') as f:
            pickle.dump({
                'descriptors_combined': descriptors_combined,
                'keypoints_count': [len(kp) for kp in keypoints_list]
            }, f)
        
        object_data = {
            **json_data,
            'descriptors_combined': descriptors_combined,
            'directory': object_dir
        }
        self.objects.append(object_data)
        
        return True, f"Objeto '{object_info['nombre']}' guardado exitosamente! Total de puntos ORB: {json_data['feature_count']}"
    
    def recognize_from_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        
        if des is None:
            return None, 0.0, len(kp) if kp else 0
        
        best_match = None
        best_similarity = 0.0
        
        for obj in self.objects:
            similarity = self.compare_features(des, obj['descriptors_combined'])
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = obj
        
        return best_match, best_similarity, len(kp)
    
    def recognize_specific_object(self, frame, target_descriptors):
        """Reconoce un objeto específico capturado previamente"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        
        if des is None or target_descriptors is None:
            return 0.0, len(kp) if kp else 0
        
        similarity = self.compare_features(des, target_descriptors)
        return similarity, len(kp)
    
    def load_objects(self):
        objects = []
        if not os.path.exists(self.storage_path):
            return objects
        
        for item in os.listdir(self.storage_path):
            item_path = os.path.join(self.storage_path, item)
            if os.path.isdir(item_path):
                json_file = None
                features_file = None
                
                for file in os.listdir(item_path):
                    if file.endswith('_metadata.json'):
                        json_file = os.path.join(item_path, file)
                    elif file.endswith('_features.pkl'):
                        features_file = os.path.join(item_path, file)
                
                if json_file and features_file:
                    try:
                        with open(json_file, 'r', encoding='utf-8') as f:
                            obj_data = json.load(f)
                        with open(features_file, 'rb') as f:
                            features = pickle.load(f)
                        obj_data['descriptors_combined'] = features['descriptors_combined']
                        obj_data['directory'] = item_path
                        objects.append(obj_data)
                    except Exception as e:
                        print(f"Error cargando objeto {item}: {e}")
        
        return objects


class ORBApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎯 Sistema ORB de Reconocimiento de Objetos")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        self.system = ORBObjectRecognition()
        self.cap = None
        self.is_capturing = False
        self.current_angle_idx = 0
        self.captured_images = []
        self.captured_features = []
        
        # Variables para detección específica
        self.target_object_image = None
        self.target_object_descriptors = None
        self.specific_detection_mode = False
        
        # Definir ROI (Región de Interés) - cuadrado verde central
        self.roi_size = 300  # Tamaño del cuadrado
        self.video_width = 640
        self.video_height = 480
        self.roi_x1 = (self.video_width - self.roi_size) // 2
        self.roi_y1 = (self.video_height - self.roi_size) // 2
        self.roi_x2 = self.roi_x1 + self.roi_size
        self.roi_y2 = self.roi_y1 + self.roi_size
        
        self.create_widgets()
        
    def create_widgets(self):
        # Frame principal con scrollbar
        main_canvas = tk.Canvas(self.root, bg='#2c3e50')
        main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(self.root, orient=tk.VERTICAL, command=main_canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        main_canvas.configure(yscrollcommand=scrollbar.set)
        
        # Frame contenedor dentro del canvas
        container_frame = ttk.Frame(main_canvas)
        canvas_frame = main_canvas.create_window((0, 0), window=container_frame, anchor=tk.NW)
        
        def configure_scroll_region(event):
            main_canvas.configure(scrollregion=main_canvas.bbox("all"))
            main_canvas.itemconfig(canvas_frame, width=event.width)
        
        container_frame.bind("<Configure>", configure_scroll_region)
        main_canvas.bind("<Configure>", lambda e: main_canvas.itemconfig(canvas_frame, width=e.width))
        
        # Título
        title_label = tk.Label(container_frame, text="🎯 Sistema ORB de Reconocimiento de Objetos",
                              font=("Arial", 16, "bold"), bg='#2c3e50', fg='white')
        title_label.pack(pady=10)
        
        # Frame de video (común para ambos modos)
        video_frame = ttk.LabelFrame(container_frame, text="Vista de Cámara", padding="10")
        video_frame.pack(fill=tk.BOTH, padx=10, pady=10)
        
        self.video_label = tk.Label(video_frame, bg='black')
        self.video_label.pack(pady=10)
        
        # Info dinámica
        self.info_label = ttk.Label(video_frame, text="", font=("Arial", 11, "bold"))
        self.info_label.pack(pady=5)
        
        # Selector de modo
        mode_frame = ttk.LabelFrame(container_frame, text="Modo de Operación", padding="10")
        mode_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.mode_var = tk.StringVar(value="store")
        ttk.Radiobutton(mode_frame, text="📦 Almacenar Objeto", 
                       variable=self.mode_var, value="store",
                       command=self.change_mode).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(mode_frame, text="🔍 Reconocer Objeto", 
                       variable=self.mode_var, value="recognize",
                       command=self.change_mode).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(mode_frame, text="📋 Lista de Objetos", 
                       variable=self.mode_var, value="list",
                       command=self.change_mode).pack(side=tk.LEFT, padx=10)
        
        # Frame para almacenar
        self.store_frame = ttk.LabelFrame(container_frame, text="Información del Objeto", padding="10")
        
        # Campos de entrada en grid compacto
        fields = [
            ("ID*:", "id"), ("Nombre*:", "nombre"), ("Tipo:", "tipo"),
            ("Categoría:", "categoria"), ("Descripción:", "descripcion"), ("Ubicación:", "ubicacion"),
            ("Cantidad:", "cantidad"), ("Equipo ID:", "equipoId")
        ]
        
        self.entries = {}
        for i, (label_text, field_name) in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2
            
            label = ttk.Label(self.store_frame, text=label_text, font=("Arial", 9))
            label.grid(row=row, column=col, sticky=tk.W, pady=3, padx=5)
            
            entry = ttk.Entry(self.store_frame, width=25)
            entry.grid(row=row, column=col+1, pady=3, padx=5)
            self.entries[field_name] = entry
        
        # Estado
        estado_label = ttk.Label(self.store_frame, text="Estado:", font=("Arial", 9))
        estado_label.grid(row=4, column=0, sticky=tk.W, pady=3, padx=5)
        
        self.estado_combo = ttk.Combobox(self.store_frame, width=22, 
                                         values=["Nuevo", "Usado", "En Mantenimiento", "Dañado"])
        self.estado_combo.set("Nuevo")
        self.estado_combo.grid(row=4, column=1, pady=3, padx=5)
        
        # Progreso
        self.progress_label = ttk.Label(self.store_frame, text="Imágenes: 0/6", font=("Arial", 9))
        self.progress_label.grid(row=4, column=2, columnspan=2, pady=3, padx=5)
        
        # Botones de almacenar
        store_btn_frame = ttk.Frame(self.store_frame)
        store_btn_frame.grid(row=5, column=0, columnspan=4, pady=10)
        
        self.start_capture_btn = ttk.Button(store_btn_frame, text="▶ Iniciar Captura", 
                                           command=self.start_capture)
        self.start_capture_btn.pack(side=tk.LEFT, padx=3)
        
        self.capture_btn = ttk.Button(store_btn_frame, text="📷 Capturar Ángulo", 
                                     command=self.capture_angle, state=tk.DISABLED)
        self.capture_btn.pack(side=tk.LEFT, padx=3)
        
        self.save_object_btn = ttk.Button(store_btn_frame, text="💾 Guardar", 
                                         command=self.save_object, state=tk.DISABLED)
        self.save_object_btn.pack(side=tk.LEFT, padx=3)
        
        self.cancel_btn = ttk.Button(store_btn_frame, text="❌ Cancelar", 
                                    command=self.cancel_capture, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=3)
        
        # Frame para reconocer
        self.recognize_frame = ttk.LabelFrame(container_frame, text="Reconocimiento", padding="10")
        
        # Frame para modo de detección
        detection_mode_frame = ttk.Frame(self.recognize_frame)
        detection_mode_frame.pack(pady=5, fill=tk.X)
        
        ttk.Label(detection_mode_frame, text="Modo de Detección:", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=5)
        
        self.detection_mode_var = tk.StringVar(value="all")
        ttk.Radiobutton(detection_mode_frame, text="🔍 Todos los objetos", 
                       variable=self.detection_mode_var, value="all",
                       command=self.change_detection_mode).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(detection_mode_frame, text="🎯 Objeto específico", 
                       variable=self.detection_mode_var, value="specific",
                       command=self.change_detection_mode).pack(side=tk.LEFT, padx=5)
        
        # Frame para captura de objeto específico
        self.specific_capture_frame = ttk.LabelFrame(self.recognize_frame, 
                                                      text="Capturar Objeto a Detectar", 
                                                      padding="10")
        
        specific_info = ttk.Label(self.specific_capture_frame, 
                                 text="📸 Coloque el objeto en el recuadro verde y capture su imagen",
                                 font=("Arial", 9))
        specific_info.pack(pady=5)
        
        specific_btn_frame = ttk.Frame(self.specific_capture_frame)
        specific_btn_frame.pack(pady=5)
        
        self.capture_target_btn = ttk.Button(specific_btn_frame, 
                                            text="📸 Capturar Objeto Objetivo",
                                            command=self.capture_target_object,
                                            state=tk.DISABLED)
        self.capture_target_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_target_btn = ttk.Button(specific_btn_frame,
                                          text="🗑️ Limpiar Objetivo",
                                          command=self.clear_target_object,
                                          state=tk.DISABLED)
        self.clear_target_btn.pack(side=tk.LEFT, padx=5)
        
        # Label para mostrar miniatura del objeto capturado
        self.target_preview_label = tk.Label(self.specific_capture_frame, 
                                            text="Sin objeto capturado",
                                            bg='#e0e0e0', width=30, height=3)
        self.target_preview_label.pack(pady=5)
        
        # Botones principales de reconocimiento
        recognize_btn_frame = ttk.Frame(self.recognize_frame)
        recognize_btn_frame.pack(pady=5)
        
        self.start_recognition_btn = ttk.Button(recognize_btn_frame, text="▶ Iniciar Reconocimiento", 
                                               command=self.start_recognition)
        self.start_recognition_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_recognition_btn = ttk.Button(recognize_btn_frame, text="⏹ Detener", 
                                              command=self.stop_recognition, state=tk.DISABLED)
        self.stop_recognition_btn.pack(side=tk.LEFT, padx=5)
        
        self.results_text = scrolledtext.ScrolledText(self.recognize_frame, height=10, font=("Courier", 8))
        self.results_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Frame para lista
        self.list_frame = ttk.LabelFrame(container_frame, text="Objetos Almacenados", padding="10")
        
        refresh_btn = ttk.Button(self.list_frame, text="🔄 Refrescar Lista", 
                                command=self.refresh_object_list)
        refresh_btn.pack(pady=5)
        
        tree_container = ttk.Frame(self.list_frame)
        tree_container.pack(fill=tk.BOTH, expand=True)
        
        tree_scroll = ttk.Scrollbar(tree_container)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.tree = ttk.Treeview(tree_container, yscrollcommand=tree_scroll.set,
                                columns=("ID", "Nombre", "Tipo", "Categoría", "Ubicación", "Cantidad", "Estado", "Puntos ORB"),
                                show="headings", height=10)
        
        for col in ["ID", "Nombre", "Tipo", "Categoría", "Ubicación", "Cantidad", "Estado", "Puntos ORB"]:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100)
        
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.config(command=self.tree.yview)
        
        # Mostrar modo inicial
        self.change_mode()
        
    def draw_roi(self, frame, color=(0, 255, 0)):
        """Dibuja el recuadro ROI en el frame"""
        cv2.rectangle(frame, (self.roi_x1, self.roi_y1), 
                     (self.roi_x2, self.roi_y2), color, 3)
        
        # Texto de instrucción
        cv2.putText(frame, "Coloque el objeto dentro del recuadro", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def extract_roi(self, frame):
        """Extrae solo la región ROI del frame"""
        roi = frame[self.roi_y1:self.roi_y2, self.roi_x1:self.roi_x2]
        return roi
    
    def change_mode(self):
        mode = self.mode_var.get()
        
        # Ocultar todos los frames
        self.store_frame.pack_forget()
        self.recognize_frame.pack_forget()
        self.list_frame.pack_forget()
        
        # Detener cámara si está activa
        if self.is_capturing:
            self.stop_all()
        
        # Mostrar frame correspondiente
        if mode == "store":
            self.store_frame.pack(fill=tk.BOTH, padx=10, pady=10)
            self.info_label.config(text="Modo: Almacenar Objeto")
        elif mode == "recognize":
            self.recognize_frame.pack(fill=tk.BOTH, padx=10, pady=10)
            self.info_label.config(text="Modo: Reconocer Objeto")
            self.change_detection_mode()
        elif mode == "list":
            self.list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            self.info_label.config(text="Modo: Lista de Objetos")
            self.refresh_object_list()
    
    def change_detection_mode(self):
        """Cambia entre modo de detección de todos los objetos o específico"""
        mode = self.detection_mode_var.get()
        
        if mode == "specific":
            self.specific_capture_frame.pack(fill=tk.X, pady=5)
            self.specific_detection_mode = True
        else:
            self.specific_capture_frame.pack_forget()
            self.specific_detection_mode = False
            self.clear_target_object()
    
    def capture_target_object(self):
        """Captura el objeto objetivo desde el ROI para detección específica"""
        if self.cap is None or not self.is_capturing:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "No se pudo capturar la imagen")
            return
        
        # Extraer ROI
        roi = self.extract_roi(frame)
        
        # Extraer características ORB
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kp, des = self.system.orb.detectAndCompute(gray, None)
        
        if des is None or len(kp) == 0:
            messagebox.showwarning("Advertencia", 
                                 "No se detectaron características ORB en el objeto.\n"
                                 "Intente con mejor iluminación o un objeto más texturizado.")
            return
        
        # Guardar imagen y descriptores del objetivo
        self.target_object_image = roi.copy()
        self.target_object_descriptors = des
        
        # Mostrar miniatura
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(roi_rgb)
        img.thumbnail((150, 150))
        imgtk = ImageTk.PhotoImage(image=img)
        self.target_preview_label.imgtk = imgtk
        self.target_preview_label.configure(image=imgtk, text="")
        
        self.clear_target_btn.config(state=tk.NORMAL)
        
        messagebox.showinfo("Éxito", 
                           f"✅ Objeto capturado exitosamente!\n"
                           f"Puntos ORB detectados: {len(kp)}\n"
                           f"Ahora se buscará solo este objeto.")
        
        # Limpiar resultados anteriores
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, f"🎯 Objeto objetivo capturado\nPuntos ORB: {len(kp)}\n"
                                        f"Buscando coincidencias...")
    
    def clear_target_object(self):
        """Limpia el objeto objetivo capturado"""
        self.target_object_image = None
        self.target_object_descriptors = None
        self.target_preview_label.configure(image='', text="Sin objeto capturado")
        self.target_preview_label.imgtk = None
        self.clear_target_btn.config(state=tk.DISABLED)
        self.results_text.delete(1.0, tk.END)
    
    def start_capture(self):
        if not self.entries['id'].get() or not self.entries['nombre'].get():
            messagebox.showerror("Error", "ID y Nombre son obligatorios")
            return
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se puede acceder a la cámara")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.video_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_height)
        
        self.is_capturing = True
        self.current_angle_idx = 0
        self.captured_images = []
        self.captured_features = []
        
        self.start_capture_btn.config(state=tk.DISABLED)
        self.capture_btn.config(state=tk.NORMAL)
        self.cancel_btn.config(state=tk.NORMAL)
        
        self.update_capture_info()
        self.show_video()
        
    def show_video(self):
        if not self.is_capturing:
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame_display = frame.copy()
            frame_display = self.draw_roi(frame_display)
            
            # Mostrar ángulo actual
            if self.current_angle_idx < len(self.system.angles):
                angle = self.system.angles[self.current_angle_idx]
                cv2.putText(frame_display, f"Angulo: {angle} ({self.current_angle_idx + 1}/6)", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        self.root.after(10, self.show_video)
        
    def update_capture_info(self):
        if self.current_angle_idx < len(self.system.angles):
            angle = self.system.angles[self.current_angle_idx]
            self.info_label.config(text=f"Ángulo: {angle} ({self.current_angle_idx + 1}/6)")
        self.progress_label.config(text=f"Imágenes: {len(self.captured_images)}/6")
        
    def capture_angle(self):
        if self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "No se pudo capturar la imagen")
            return
        
        # Extraer solo el ROI
        roi = self.extract_roi(frame)
        
        angle = self.system.angles[self.current_angle_idx]
        self.captured_images.append({'angle': angle, 'frame': roi.copy()})
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kp, des = self.system.orb.detectAndCompute(gray, None)
        
        if des is not None:
            self.captured_features.append((kp, des))
            messagebox.showinfo("Éxito", f"Capturado {angle}: {len(kp)} puntos ORB detectados")
        else:
            messagebox.showwarning("Advertencia", "No se detectaron características ORB")
        
        self.current_angle_idx += 1
        
        if self.current_angle_idx >= len(self.system.angles):
            self.is_capturing = False
            self.cap.release()
            self.capture_btn.config(state=tk.DISABLED)
            self.save_object_btn.config(state=tk.NORMAL)
            messagebox.showinfo("Completo", "¡Todas las imágenes capturadas!")
            self.video_label.config(image='')
        else:
            self.update_capture_info()
        
    def save_object(self):
        object_info = {
            'id': self.entries['id'].get(),
            'nombre': self.entries['nombre'].get(),
            'tipo': self.entries['tipo'].get(),
            'categoria': self.entries['categoria'].get(),
            'descripcion': self.entries['descripcion'].get(),
            'ubicacion': self.entries['ubicacion'].get(),
            'cantidad': int(self.entries['cantidad'].get() or 1),
            'estado': self.estado_combo.get(),
            'equipoId': self.entries['equipoId'].get()
        }
        
        keypoints_list = [item[0] for item in self.captured_features]
        descriptors_list = [item[1] for item in self.captured_features]
        features = (keypoints_list, descriptors_list)
        
        success, message = self.system.save_object(object_info, self.captured_images, features)
        
        if success:
            messagebox.showinfo("Éxito", message)
            self.clear_form()
        else:
            response = messagebox.askyesno("Duplicado Detectado", 
                                          f"{message}\n\n¿Deseas guardar de todos modos?")
        
    def clear_form(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self.estado_combo.set("Nuevo")
        self.captured_images = []
        self.captured_features = []
        self.current_angle_idx = 0
        self.start_capture_btn.config(state=tk.NORMAL)
        self.capture_btn.config(state=tk.DISABLED)
        self.save_object_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.DISABLED)
        self.update_capture_info()
        
    def cancel_capture(self):
        self.is_capturing = False
        if self.cap is not None:
            self.cap.release()
        self.video_label.config(image='')
        self.clear_form()
        
    def start_recognition(self):
        if self.specific_detection_mode and self.target_object_descriptors is None:
            messagebox.showwarning("Advertencia", 
                                 "Debe capturar primero el objeto objetivo\n"
                                 "usando el botón '📸 Capturar Objeto Objetivo'")
            return
        
        if not self.specific_detection_mode and not self.system.objects:
            messagebox.showwarning("Advertencia", "No hay objetos almacenados en el sistema")
            return
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se puede acceder a la cámara")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.video_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_height)
        
        self.is_capturing = True
        self.start_recognition_btn.config(state=tk.DISABLED)
        self.stop_recognition_btn.config(state=tk.NORMAL)
        
        if self.specific_detection_mode:
            self.capture_target_btn.config(state=tk.NORMAL)
        
        self.show_recognition_video()
        
    def show_recognition_video(self):
        if not self.is_capturing:
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame_display = frame.copy()
            
            # Cambiar color del ROI según el modo
            roi_color = (255, 0, 255) if self.specific_detection_mode else (0, 255, 0)
            frame_display = self.draw_roi(frame_display, roi_color)
            
            # Extraer ROI para reconocimiento
            roi = self.extract_roi(frame)
            
            if self.specific_detection_mode:
                # Modo de detección específica
                if self.target_object_descriptors is not None:
                    similarity, kp_count = self.system.recognize_specific_object(
                        roi, self.target_object_descriptors)
                    
                    cv2.putText(frame_display, f"Puntos ORB: {kp_count}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                    cv2.putText(frame_display, f"Modo: Objeto Especifico", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                    
                    if similarity > 40.0:  # Umbral más bajo para objeto específico
                        cv2.putText(frame_display, f"OBJETO DETECTADO!", (10, 150),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(frame_display, f"Similitud: {similarity:.1f}%", (10, 180),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # Actualizar resultados
                        self.update_specific_detection_results(similarity, kp_count)
                    else:
                        cv2.putText(frame_display, f"Buscando... ({similarity:.1f}%)", (10, 150),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            else:
                # Modo de detección general
                match, similarity, kp_count = self.system.recognize_from_frame(roi)
                
                cv2.putText(frame_display, f"Puntos ORB: {kp_count}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame_display, f"Modo: Todos los objetos", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                if match and similarity > 50.0:
                    cv2.putText(frame_display, f"Detectado: {match['nombre']}", (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame_display, f"Similitud: {similarity:.1f}%", (10, 180),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    self.update_recognition_results(match, similarity)
            
            frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        self.root.after(10, self.show_recognition_video)
    
    def update_specific_detection_results(self, similarity, kp_count):
        """Actualiza los resultados para detección de objeto específico"""
        result_text = f"""╔══════════════════════════════╗
║   DETECCIÓN DE OBJETO        ║
║   ESPECÍFICO                 ║
╚══════════════════════════════╝

Estado:      ✅ OBJETO DETECTADO
Similitud:   {similarity:.2f}%
Puntos ORB:  {kp_count}
Confianza:   {'Alta' if similarity > 70 else 'Media' if similarity > 50 else 'Baja'}

El objeto capturado ha sido
encontrado en el campo de visión.
"""
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, result_text)
        
    def update_recognition_results(self, match, similarity):
        result_text = f"""╔══════════════════════════════╗
║   OBJETO RECONOCIDO          ║
╚══════════════════════════════╝
Nombre:    {match['nombre']}
ID:        {match['id']}
Tipo:      {match['tipo']}
Categoría: {match['categoria']}
Ubicación: {match['ubicacion']}
Cantidad:  {match['cantidad']}
Estado:    {match['estado']}
Similitud: {similarity:.2f}%
"""
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, result_text)
        
    def stop_recognition(self):
        self.is_capturing = False
        if self.cap is not None:
            self.cap.release()
        self.video_label.config(image='')
        self.start_recognition_btn.config(state=tk.NORMAL)
        self.stop_recognition_btn.config(state=tk.DISABLED)
        self.capture_target_btn.config(state=tk.DISABLED)
        
    def stop_all(self):
        self.is_capturing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.config(image='')
        
    def refresh_object_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        self.system.objects = self.system.load_objects()
        
        for obj in self.system.objects:
            self.tree.insert("", tk.END, values=(
                obj['id'], obj['nombre'], obj['tipo'], obj['categoria'],
                obj['ubicacion'], obj['cantidad'], obj['estado'], obj['feature_count']
            ))
    
    def on_closing(self):
        self.stop_all()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ORBApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()