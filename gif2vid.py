print("** Welcome to GIF/WEBP 2 VID")
import os
import sys
import shutil
from pathlib import Path

from PIL import Image
import numpy as np

print("⌛ loading moviepy...")
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
from moviepy.editor import VideoFileClip, ImageSequenceClip

def load_media_as_clip(file_path):
    """
    Función inteligente que decide cómo cargar el archivo dependiendo si es GIF o WEBP.
    """
    ext = file_path.suffix.lower()
    
    if ext == ".gif":
        return VideoFileClip(str(file_path))
        
    elif ext == ".webp":
        # Usamos "with" para asegurar que el archivo se cierre y libere tras leer los frames,
        # de lo contrario, Windows no nos dejará mover el archivo original.
        with Image.open(str(file_path)) as img:
            frames =[]
            try:
                while True:
                    frames.append(np.array(img.convert("RGB")))
                    img.seek(img.tell() + 1)
            except EOFError:
                pass # Fin de los frames
            
            duration_ms = img.info.get('duration', 100)
            if duration_ms == 0: 
                duration_ms = 100 
                
            fps = 1000 / duration_ms
            
        return ImageSequenceClip(frames, fps=fps)

def convert_media(input_path):
    # Directorio raíz proporcionado
    source_dir = Path(input_path).resolve()
    
    if not source_dir.is_dir():
        print(f"Error: {source_dir} is not a valid directory.")
        return

    # Crear la carpeta de respaldo en la raíz del path dado
    backup_dir = source_dir / "gif2vid_src"
    backup_dir.mkdir(exist_ok=True)

    # 1. Búsqueda RECURSIVA con rglob("*")
    valid_extensions = {".gif", ".webp"}
    media_files =[]
    
    for f in source_dir.rglob("*"):
        # Verificamos que sea archivo, que la extensión sea válida, 
        # y omitimos la carpeta de respaldo para evitar reprocesar.
        if f.is_file() and f.suffix.lower() in valid_extensions and "gif2vid_src" not in f.parts:
            media_files.append(f)

    if not media_files:
        print(f"No GIF or WEBP files found in {source_dir} or its subdirectories.")
        return

    print(f"Found {len(media_files)} files. Starting conversion...")

    for media_path in media_files:
        # 2. Guardar el video convertido en la misma ruta exacta del original
        output_file = media_path.parent / f"{media_path.stem}.mp4"
        print(f"\nConverting: {media_path.name} \n -> Saving to: {output_file.parent}")
        
        conversion_successful = False
        
        try:
            clip = load_media_as_clip(media_path)
            
            w, h = clip.size
            if w % 2 != 0 or h % 2 != 0:
                new_w = w - (w % 2)
                new_h = h - (h % 2)
                clip = clip.crop(x1=0, y1=0, x2=new_w, y2=new_h)

            clip.write_videofile(
                str(output_file), 
                codec="libx264", 
                audio=False, 
                ffmpeg_params=["-pix_fmt", "yuv420p"], 
                logger=None 
            )
            # Cerrar explícitamente el clip para liberar el archivo original (importante para moverlo luego)
            clip.close()
            
            print(f"Done: ✅ {output_file.name}")
            conversion_successful = True
            
        except Exception as e:
            print(f" >❌ Failed to convert {media_path.name}: {e}")

        # 3. Mover el archivo original si la conversión fue exitosa
        if conversion_successful:
            try:
                dest_file = backup_dir / media_path.name
                
                # Prevención de sobreescritura: Si ya existe un archivo con ese nombre en gif2vid_src, le añade un número
                counter = 1
                while dest_file.exists():
                    dest_file = backup_dir / f"{media_path.stem}_{counter}{media_path.suffix}"
                    counter += 1
                
                shutil.move(str(media_path), str(dest_file))
                print(f" └─ Moved original to: {backup_dir.name}/{dest_file.name}")
            except Exception as e:
                print(f" >⚠️ Converted successfully, but failed to move original {media_path.name}: {e}")

    print(f"\n🎉 All tasks completed! Originals moved to: {backup_dir}")

if __name__ == "__main__":
    print("⚙️ Starting...")
    target_path = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    print(f"Target path: {target_path}")
    convert_media(target_path)