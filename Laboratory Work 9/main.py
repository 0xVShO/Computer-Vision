import argparse
import math
import time
from pathlib import Path
import cv2
import numpy as np

from cube_render import CubeRenderer
from face_auth import FaceAuth
from hand_tracker import HandTracker
from network_peer import NetworkPeer

# Для запуска камери на ПК - python main.py --name Node-A --camera 0 --folder ./FolderA --tcp-port 8765      
# Для запуску IP-камери на телефоні - python main.py --name Node-B --camera "[IP адреса]" --folder ./FolderB --tcp-port 8766     

def list_files(folder: Path) -> list[Path]:
    """Отримання відсортованого списку файлів у робочій папці вузла"""
    folder.mkdir(parents=True, exist_ok=True)
    return sorted(p for p in folder.iterdir() if p.is_file())


def parse_args() -> argparse.Namespace:
    """Розбір аргументів командного рядка для запуску незалежного екземпляра вузла"""
    parser = argparse.ArgumentParser(description="SpatialDrop MVP")
    parser.add_argument("--name", default="Node-A", help="Назва вузла")
    parser.add_argument("--camera", default="0", help="Індекс веб-камери (0) або URL потоку телефону")
    parser.add_argument("--folder", default="./folder_a", help="Робоча папка вузла")
    parser.add_argument("--tcp-port", type=int, default=8765, help="Унікальний TCP-порт роздачі")
    parser.add_argument("--udp-port", type=int, default=45454, help="Спільний UDP-порт виявлення")
    parser.add_argument("--no-face-auth", action="store_true", help="Вимкнути перевірку обличчя")
    return parser.parse_args()


def main() -> None:
    """Головна функція запуску вузла SpatialDrop"""
    args = parse_args()
    folder = Path(args.folder).resolve()
    files = list_files(folder)
    file_idx = 0

    # Блок ініціалізації модулів біометрії, мережі, камери та трекера руки
    face_auth = FaceAuth(disabled=args.no_face_auth)
    net = NetworkPeer(args.name, folder, args.udp_port, args.tcp_port)
    tracker = HandTracker()

    cam_src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(cam_src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    width, height = 640, 480
    bg_gradient = CubeRenderer.create_gradient_bg(width, height)
    window_title = f"SpatialDrop - {args.name}"

    # Блок змінних стану скінченного автомата та анімації куба
    state = "IDLE"  # IDLE | GRABBED | CARRIED_OUT | RECEIVE_HOLD | FLY_IN
    ar_alpha = 0.0
    cube_pos = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    cube_scale = 1.0
    cube_alpha = 1.0
    idle_angle = 0.0
    rot_mat = CubeRenderer.euler_rotation(0.35, 0.0)

    hand_missing_since: float | None = None
    last_seen_pinched = False
    receive_enter_ts = 0.0
    fly_in_start = 0.0

    toast_text = "Pinch to grab file | [N] next file | [R] refresh | [Q] quit"
    toast_until = time.monotonic() + 5.0

    def show_toast(text: str, duration: float = 3.2) -> None:
        nonlocal toast_text, toast_until
        toast_text = text
        toast_until = time.monotonic() + duration

    try:
        while True:
            now = time.monotonic()

            # 1. Опитування мережевих подій
            net.poll()
            if net.last_status_msg:
                show_toast(net.last_status_msg, 3.5)
                net.last_status_msg = ""
                if state == "CARRIED_OUT" and not net.has_outgoing():
                    state = "IDLE"

            # 2. Зчитування та нормалізація кадру камери до 640x480
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                waiting_img = bg_gradient.copy()
                cv2.putText(
                    waiting_img, "Waiting for camera...", (185, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 220, 255), 2
                )
                cv2.imshow(window_title, waiting_img)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
                    break
                continue

            frame = cv2.resize(raw_frame, (width, height))
            frame = cv2.flip(frame, 1)  # Дзеркальне відображення для природного AR

            # 3. Трекінг кисті та логіка скінченного автомата жестів (FSM)
            hand = tracker.process_frame(frame)
            if hand["detected"]:
                hand_missing_since = None
                last_seen_pinched = hand["is_pinched"]
                pinch_px = hand["pinch_px"]
                pinch_ratio = hand["pinch_ratio"]

                if state == "IDLE":
                    # Якщо є активна вхідна пропозиція — переходимо в режим прийому
                    if net.incoming_offer is not None and not net.has_outgoing():
                        state = "RECEIVE_HOLD"
                        receive_enter_ts = now
                    elif hand["is_pinched"]:
                        files = list_files(folder)
                        if not files:
                            show_toast("Working folder is empty!", 2.8)
                        else:
                            selected_file = files[file_idx % len(files)]
                            embedding = face_auth.extract_embedding(frame)
                            if not face_auth.disabled and embedding is None:
                                show_toast("Face not detected! Look at camera.", 2.5)
                            else:
                                state = "GRABBED"
                                net.start_offer(
                                    selected_file,
                                    embedding,
                                    auth_required=not face_auth.disabled
                                )
                                show_toast(f"Grabbed: {selected_file.name}", 2.8)

                elif state == "GRABBED":
                    inside_frame = (
                        0.08 * width < pinch_px[0] < 0.92 * width
                        and 0.08 * height < pinch_px[1] < 0.92 * height
                    )
                    if not hand["is_pinched"]:
                        if inside_frame:
                            # Розтискання пальців всередині кадру -> скасування передачі
                            net.cancel_offer()
                            state = "IDLE"
                            show_toast("Transfer cancelled", 2.0)
                        else:
                            # Вихід на межі кадру -> перенесення на інший пристрій
                            net.refresh_offer_ttl()
                            state = "CARRIED_OUT"
                            show_toast("Carrying (25s) - drop on another screen!", 3.5)

                elif state == "RECEIVE_HOLD":
                    if net.incoming_offer is None:
                        state = "IDLE"
                    elif (
                        not hand["is_pinched"]
                        and pinch_ratio > 0.58
                        and (now - receive_enter_ts) > 0.25
                    ):
                        # Блок одноразової перевірки обличчя отримувача
                        offer = net.incoming_offer
                        verified = True
                        similarity = 1.0

                        if offer.get("auth_required") and not face_auth.disabled:
                            receiver_emb = face_auth.extract_embedding(frame)
                            sender_emb = offer.get("face_embedding")
                            if receiver_emb is None or sender_emb is None:
                                verified = False
                                show_toast("Denied: face not detected", 3.0)
                            else:
                                similarity = face_auth.compare_embeddings(sender_emb, receiver_emb)
                                verified = similarity >= FaceAuth.THRESHOLD
                                if not verified:
                                    show_toast(f"Denied: face mismatch ({similarity:.2f})", 3.2)

                        if verified:
                            try:
                                saved_path = net.download_incoming_file(offer)
                                files = list_files(folder)
                                state = "FLY_IN"
                                fly_in_start = now
                                show_toast(
                                    f"Received {saved_path.name} (score {similarity:.2f})",
                                    4.0
                                )
                            except Exception as exc:
                                state = "IDLE"
                                show_toast(f"Download error: {exc}", 3.5)
                        else:
                            state = "IDLE"
            else:
                # Блок обробки виходу руки за межі кадру
                if hand_missing_since is None:
                    hand_missing_since = now

                if state == "GRABBED" and (now - hand_missing_since) > 0.18:
                    if last_seen_pinched:
                        net.refresh_offer_ttl()
                        state = "CARRIED_OUT"
                        show_toast("Carrying (25s) - drop on another screen!", 3.5)
                    else:
                        net.cancel_offer()
                        state = "IDLE"
                    tracker.reset_pinch()
                elif state == "RECEIVE_HOLD" and (now - hand_missing_since) > 0.35:
                    state = "IDLE"
                    tracker.reset_pinch()

            # 4. Оновлення плавних параметрів анімації куба та AR-переходу
            target_ar = 1.0 if state in ("GRABBED", "RECEIVE_HOLD") else 0.0
            ar_alpha += (target_ar - ar_alpha) * 0.18

            if state == "IDLE":
                idle_angle += 0.03
                target_pos = np.array(
                    [width / 2.0, height / 2.0 + math.sin(idle_angle * 1.3) * 10.0],
                    dtype=np.float32
                )
                cube_pos += (target_pos - cube_pos) * 0.14
                cube_scale += (1.05 - cube_scale) * 0.15
                cube_alpha += (1.0 - cube_alpha) * 0.15
                rot_mat = CubeRenderer.euler_rotation(0.35, idle_angle)

            elif state in ("GRABBED", "RECEIVE_HOLD"):
                if hand["detected"]:
                    target_scale = float(np.clip(0.35 + hand["pinch_ratio"] * 1.1, 0.35, 1.35))
                    cube_pos += (np.array(hand["pinch_px"], dtype=np.float32) - cube_pos) * 0.32
                    cube_scale += (target_scale - cube_scale) * 0.25
                    if hand["rot_mat"] is not None:
                        rot_mat = hand["rot_mat"]
                cube_alpha = 1.0

            elif state == "CARRIED_OUT":
                cube_alpha = max(0.0, cube_alpha - 0.12)

            elif state == "FLY_IN":
                progress = min(1.0, (now - fly_in_start) / 0.55)
                center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
                cube_pos += (center - cube_pos) * 0.25
                cube_scale = max(0.08, cube_scale * 0.88)
                cube_alpha = max(0.0, 1.0 - progress)
                rot_mat = CubeRenderer.euler_rotation(0.35, idle_angle + progress * 4.0)
                if progress >= 1.0:
                    state = "IDLE"

            # 5. Композиція фону, 3D-куба та інформаційних панелей HUD
            canvas = cv2.addWeighted(frame, ar_alpha, bg_gradient, 1.0 - ar_alpha, 0)
            cube_color = (220, 255, 80) if state == "RECEIVE_HOLD" else (255, 220, 60)
            canvas = CubeRenderer.draw_cube(
                canvas,
                (float(cube_pos[0]), float(cube_pos[1])),
                cube_scale,
                rot_mat,
                cube_alpha,
                cube_color
            )

            current_name = files[file_idx % len(files)].name if files else "<empty>"
            header = f"{args.name} | State: {state} | File: {current_name}"
            cv2.rectangle(canvas, (0, 0), (width, 34), (15, 25, 45), -1)
            cv2.putText(
                canvas, header, (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA
            )

            if net.incoming_offer is not None and state == "IDLE":
                banner = (
                    f"INCOMING from {net.incoming_offer['node_name']}: "
                    f"{net.incoming_offer['filename']} (show hand & open)"
                )
                cv2.rectangle(canvas, (0, height - 64), (width, height - 34), (20, 75, 95), -1)
                cv2.putText(
                    canvas, banner, (12, height - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
                )

            if now < toast_until and toast_text:
                cv2.rectangle(canvas, (0, height - 32), (width, height), (15, 35, 65), -1)
                cv2.putText(
                    canvas, toast_text, (12, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 255), 1, cv2.LINE_AA
                )

            cv2.imshow(window_title, canvas)

            # 6. Обробка клавіатурних команд
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("n"):
                files = list_files(folder)
                if files:
                    file_idx = (file_idx + 1) % len(files)
                    show_toast(f"Selected: {files[file_idx].name}", 2.0)
            elif key == ord("r"):
                files = list_files(folder)
                show_toast(f"Folder refreshed ({len(files)} files)", 2.0)

    finally:
        net.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()