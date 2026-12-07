import cv2
import numpy as np
from tqdm import tqdm

detect_conditions = [
    "best detection",
    "left most",
    "right most",
    "top most",
    "bottom most",
    "middle",
    "biggest",
    "smallest",
]

swap_options_list = [
    "All Face",
    "Specific Face",
    "Age less than",
    "Age greater than",
    "All Male",
    "All Female",
    "Left Most",
    "Right Most",
    "Top Most",
    "Bottom Most",
    "Middle",
    "Biggest",
    "Smallest",
]

def get_single_face(faces, method="best detection"):
    if not faces:
        return None

    total_faces = len(faces)
    if total_faces == 1:
        return faces[0]

    # Note: Using object attributes (face.bbox) instead of dict keys (face['bbox'])
    if method == "best detection":
        return sorted(faces, key=lambda face: face.det_score)[-1]
    elif method == "left most":
        return sorted(faces, key=lambda face: face.bbox[0])[0]
    elif method == "right most":
        return sorted(faces, key=lambda face: face.bbox[0])[-1]
    elif method == "top most":
        return sorted(faces, key=lambda face: face.bbox[1])[0]
    elif method == "bottom most":
        return sorted(faces, key=lambda face: face.bbox[1])[-1]
    elif method == "middle":
        return sorted(faces, key=lambda face: (
                (face.bbox[0] + face.bbox[2]) / 2 - 0.5) ** 2 +
                ((face.bbox[1] + face.bbox[3]) / 2 - 0.5) ** 2)[len(faces) // 2]
    elif method == "biggest":
        return sorted(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))[-1]
    elif method == "smallest":
        return sorted(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))[0]
    
    return faces[0]


def analyse_face(image, model, return_single_face=True, detect_condition="best detection", scale=1.0):
    faces = model.get(image)
    
    # Scale landmarks if necessary
    if scale != 1.0: 
        for i, face in enumerate(faces):
            landmark = face.kps
            center = np.mean(landmark, axis=0)
            landmark = center + (landmark - center) * scale
            faces[i].kps = landmark

    if not return_single_face:
        return faces

    return get_single_face(faces, method=detect_condition)


def cosine_distance(a, b):
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    return 1 - np.dot(a, b)


def get_analysed_data(face_analyser, image_sequence, source_data, swap_condition="All face", detect_condition="left most", scale=1.0):
    # Prepare Source
    if swap_condition != "Specific Face":
        source_path, age = source_data
        source_image = cv2.imread(source_path)
        analysed_source = analyse_face(source_image, face_analyser, return_single_face=True, detect_condition=detect_condition, scale=scale)
    else:
        analysed_source_specifics = []
        source_specifics, threshold = source_data
        for source, specific in zip(*source_specifics):
            if source is None or specific is None:
                continue
            analysed_source = analyse_face(source, face_analyser, return_single_face=True, detect_condition=detect_condition, scale=scale)
            analysed_specific = analyse_face(specific, face_analyser, return_single_face=True, detect_condition=detect_condition, scale=scale)
            analysed_source_specifics.append([analysed_source, analysed_specific])

    analysed_target_list = []
    analysed_source_list = []
    whole_frame_eql_list = []
    num_faces_per_frame = []

    for frame_path in tqdm(image_sequence, desc="Analysing face data"):
        frame = cv2.imread(frame_path)
        analysed_faces = analyse_face(frame, face_analyser, return_single_face=False, detect_condition=detect_condition, scale=scale)

        current_frame_faces = []

        # Filter faces based on condition
        if swap_condition in ["Left Most", "Right Most", "Top Most", "Bottom Most", "Middle", "Biggest", "Smallest"]:
            face = get_single_face(analysed_faces, method=swap_condition.lower())
            if face:
                current_frame_faces.append(face)
        else:
            for face in analysed_faces:
                if swap_condition == "All Face":
                    current_frame_faces.append(face)
                elif swap_condition == "All Male" and face.sex == "M":
                    current_frame_faces.append(face)
                elif swap_condition == "All Female" and face.sex == "F":
                    current_frame_faces.append(face)
                elif swap_condition == "Age less than" and face.age < age:
                    current_frame_faces.append(face)
                elif swap_condition == "Age greater than" and face.age > age:
                    current_frame_faces.append(face)
                elif swap_condition == "Specific Face":
                    # Simple specific face logic for compatibility
                    for src_face, spec_face in analysed_source_specifics:
                        if cosine_distance(spec_face.embedding, face.embedding) < threshold:
                            current_frame_faces.append(face)
                            break # Match found

        # Append results
        for target in current_frame_faces:
            analysed_target_list.append(target)
            # For simplicity in this legacy function, we use the primary source
            # In specific face mode, this needs to be mapped correctly
            if swap_condition == "Specific Face":
                # Fallback or mapping logic required here for full specific face support
                analysed_source_list.append(analysed_source_specifics[0][0]) 
            else:
                analysed_source_list.append(analysed_source)
            whole_frame_eql_list.append(frame_path)

        num_faces_per_frame.append(len(current_frame_faces))

    return analysed_target_list, analysed_source_list, whole_frame_eql_list, num_faces_per_frame