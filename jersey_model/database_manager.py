import psycopg2
from psycopg2.extras import execute_values
from typing import Dict, List, Tuple, Any
from datetime import timedelta
import re
from types_config import TrackingData, Prediction
import os
from minio import Minio
from minio.error import S3Error
from werkzeug.datastructures import FileStorage

class DatabaseManager:
    def __init__(self, config: Dict[str, str], s3_config: Dict[str, str]):
        self.config = config
        self.s3_client = Minio(
            s3_config['public_endpoint'],
            access_key=s3_config['access_key'],
            secret_key=s3_config['secret_key'],
            secure=False  # Mettre à True si votre MinIO utilise HTTPS
        )

    def get_connection(self):
        return psycopg2.connect(**self.config)

    def upload_video_to_s3(self, file: FileStorage, bucket_name: str, object_name: str = None) -> str:
        """
        Téléverse un fichier vidéo vers un bucket S3 et retourne le nom de l'objet.
        Si object_name est fourni, il est utilisé comme nom de l'objet S3, sinon le nom du fichier original est utilisé.
        """
        try:
            final_object_name = object_name if object_name else file.filename
            found = self.s3_client.bucket_exists(bucket_name)
            if not found:
                self.s3_client.make_bucket(bucket_name)
                print(f"Bucket '{bucket_name}' créé.")
            else:
                print(f"Bucket '{bucket_name}' existe déjà.")

            file.seek(0, os.SEEK_END)
            file_size = file.tell()
            file.seek(0)

            self.s3_client.put_object(
                bucket_name, final_object_name, file, length=file_size, content_type='video/mp4'
            )
            print(f"'{final_object_name}' a été téléversé avec succès dans le bucket '{bucket_name}'.")
            return final_object_name
        except S3Error as exc:
            print("Une erreur S3 est survenue.", exc)
            raise exc

    def generate_presigned_put_url(self, bucket_name: str, object_name: str, expiration: int = 3600) -> str:
        """
        Génère une URL pré-signée pour le téléversement d'un objet vers un bucket S3.
        """
        try:
            # Assurez-vous que le bucket existe
            found = self.s3_client.bucket_exists(bucket_name)
            if not found:
                self.s3_client.make_bucket(bucket_name)
                print(f"Bucket '{bucket_name}' créé.")
            else:
                print(f"Bucket '{bucket_name}' existe déjà.")

            url = self.s3_client.presigned_put_object(
                bucket_name,
                object_name,
                expires=timedelta(seconds=expiration)
            )
            return url
        except S3Error as exc:
            print("Une erreur S3 est survenue lors de la génération de l'URL pré-signée.", exc)
            raise exc

    def extract_frame_index(self, image_id: str) -> int:
        # Legacy fallback for JSON entries that lack an explicit `frame` field.
        # image_id format from write_json_file_team.py is f"3{video_id}{frame_num.zfill(6)}",
        # so the frame number is the last 6 digits — a greedy r'(\d+)$' would otherwise
        # swallow the whole numeric string (video_id included) and produce wrong indices.
        s = str(image_id)
        match = re.search(r'(\d{1,6})$', s)
        return int(match.group(1)) if match else 0
    

    def get_all_videos(self) -> List[str]:
        """Récupère la liste des noms de fichiers traités."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            cur.execute("SELECT filename FROM videos ORDER BY created_at DESC;")
            return [row[0] for row in cur.fetchall()]
        finally:
            cur.close()
            conn.close()

    def process_json_data(self, data: TrackingData, user_id: int) -> int :

        predictions: List[Prediction] = data.get('predictions', [])
        if not predictions:
            return 0

        video_filename: str = predictions[0].get('video_id', 'unknown_video')

        conn = self.get_connection()
        cur = conn.cursor()

        try:
            # user_id n'est posé qu'à la création de la vidéo ; en cas de conflit
            # (réinférence) le propriétaire d'origine est conservé.
            cur.execute("""
                INSERT INTO videos (filename, fps, user_id) VALUES (%s, %s, %s)
                ON CONFLICT (filename) DO UPDATE SET fps = EXCLUDED.fps
                RETURNING id;
            """, (video_filename, 25, user_id))
            
            res_v = cur.fetchone()
            video_db_id: int = res_v[0] if res_v else 0

            tracks_map: dict[int, int] = {} 
            
            for p in predictions:
                t_id_json: int = p['track_id']
                if t_id_json not in tracks_map:
                    attr = p.get('attributes', {})
                    cur.execute("""
                        INSERT INTO tracks (video_id, track_id_json, role, jersey, team)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (video_id, track_id_json) 
                        DO UPDATE SET role = EXCLUDED.role, jersey = EXCLUDED.jersey, team = EXCLUDED.team
                        RETURNING id;
                    """, (video_db_id, t_id_json, attr.get('role'), attr.get('jersey'), attr.get('team')))
                    
                    res_t = cur.fetchone()
                    if res_t:
                        tracks_map[t_id_json] = res_t[0]

            prediction_rows: List[Tuple[Any, ...]] = []
            
            for p in predictions:
                # Prefer the explicit `frame` field emitted by write_json_file_team.py.
                # Fall back to parsing image_id only for legacy JSONs that predate it.
                frame_idx = p['frame'] if 'frame' in p and p['frame'] is not None \
                    else self.extract_frame_index(p['image_id'])
                prediction_rows.append((
                    tracks_map[p['track_id']],
                    int(frame_idx),
                    p['bbox_pitch']['x_bottom_middle'],
                    p['bbox_pitch']['y_bottom_middle'],
                    p['bbox_image']['x'],
                    p['bbox_image']['y'],
                    p['bbox_image']['w'],
                    p['bbox_image']['h']
                ))

            execute_values(cur, """
                INSERT INTO predictions (track_id, frame_index, x_pitch, y_pitch, 
                                        bbox_image_x, bbox_image_y, bbox_image_w, bbox_image_h)
                VALUES %s
            """, prediction_rows)

            conn.commit()
            return len(prediction_rows)

        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
            conn.close()


    def get_video_data_by_filename(self, filename: str) -> TrackingData:
        """Reconstruit le JSON de tracking complet pour une vidéo donnée."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
           
            query = """
                SELECT 
                    t.track_id_json, t.role, t.jersey, t.team,
                    p.frame_index, p.x_pitch, p.y_pitch,
                    p.bbox_image_x, p.bbox_image_y, p.bbox_image_w, p.bbox_image_h, t.id, t.changed, t.verified
                FROM predictions p
                JOIN tracks t ON p.track_id = t.id
                JOIN videos v ON t.video_id = v.id
                WHERE v.filename = %s
                ORDER BY p.frame_index ASC;
            """
            cur.execute(query, (filename,))
            rows = cur.fetchall()

            predictions: List[Prediction] = []
            for r in rows:
               
                pred: Prediction = {
                    "id": r[11],
                    "track_id": r[0],
                    "video_id": filename,
                    "image_id": f"frame_{r[4]}", 
                    "attributes": {
                        "role": r[1],
                        "jersey": r[2],
                        "team": r[3]
                    },
                    "bbox_pitch": {
                        "x_bottom_middle": r[5],
                        "y_bottom_middle": r[6]
                    },
                    "bbox_image": {
                        "x": r[7], "y": r[8], "w": r[9], "h": r[10]
                    }, 
                    "changed": r[12], 
                    "verified": r[13]
                }
                predictions.append(pred)

            return {"predictions": predictions}
        finally:
            cur.close()
            conn.close()

    def update_track_by_id(self, track_db_id: int, attributes: Dict[str, Any]) -> bool:
        """Met à jour les attributs (role, jersey, team) d'un track en utilisant son identifiant interne."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            update_fields = []
            params = []

            if 'role' in attributes:
                update_fields.append("role = %s")
                params.append(attributes['role'])
            if 'jersey' in attributes:
                update_fields.append("jersey = %s")
                params.append(attributes['jersey'])
            if 'team' in attributes:
                update_fields.append("team = %s")
                params.append(attributes['team'])

            if not update_fields:
                return False

            update_fields.append("Changed = %s")
            params.append(True)

            params.append(track_db_id)
            query = f"""
                UPDATE tracks
                SET {', '.join(update_fields)}
                WHERE id = %s
                RETURNING id;
            """

            cur.execute(query, params)
            result = cur.fetchone()
            conn.commit()
            return result is not None
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
            conn.close()

    def verify_track(self, track_db_id: int) -> bool:
        """Marque un track comme vérifié."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            query = """
                UPDATE tracks
                SET verified = TRUE
                WHERE id = %s
                RETURNING id;
            """
            cur.execute(query, (track_db_id,))
            result = cur.fetchone()
            conn.commit()
            return result is not None
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
            conn.close()



    def split_track(self, original_track_db_id: int, split_frame_index: int) -> int:
        """
        Scinde un track en deux à partir d'une frame donnée.
        Les prédictions avant split_frame_index restent sur original_track_db_id.
        Les prédictions à partir de split_frame_index sont déplacées vers un nouveau track.
        
        Retourne:
            int: L'identifiant en base de données (id) du nouveau track créé.
        """
        conn = self.get_connection()
        cur = conn.cursor()
        
        try:
            # 1. Récupérer les métadonnées du track original (pour le dupliquer)
            cur.execute("""
                SELECT video_id, role, jersey, team 
                FROM tracks 
                WHERE id = %s;
            """, (original_track_db_id,))
            track_data = cur.fetchone()
            
            if not track_data:
                raise ValueError(f"Le track avec l'ID {original_track_db_id} n'existe pas.")
            print("apres select track")
            video_id, role, jersey, team = track_data

            # 2. Déterminer un nouveau 'track_id_json' libre pour cette vidéo
            # On prend le max actuel et on fait +1 pour éviter les conflits
            cur.execute("""
                SELECT COALESCE(MAX(track_id_json), 0) + 1 
                FROM tracks 
                WHERE video_id = %s;
            """, (video_id,))
            new_track_id_json = cur.fetchone()[0]
            print(f"nouvel ID JSON pour le track : {new_track_id_json}")
            # 3. Créer le nouveau Track en base (le "Track B")
            # On marque changed = True car c'est une modification manuelle
            cur.execute("""
                INSERT INTO tracks (video_id, track_id_json, role, jersey, team, changed)
                VALUES (%s, %s, %s, %s, %s, TRUE)
                RETURNING id;
            """, (video_id, new_track_id_json, role, jersey, team))
            new_track_db_id = cur.fetchone()[0]
            print(f"nouvel ID DB pour le track : {new_track_db_id}")
            # 4. Transférer les prédictions vers le nouveau track
            # C'est ici qu'on "scinde" la donnée réelle
            print(f"Déplacement des prédictions du track DB_ID={original_track_db_id} vers DB_ID={new_track_db_id} à partir de la frame {split_frame_index}")
            cur.execute("""
                UPDATE predictions
                SET track_id = %s
                WHERE track_id = %s AND frame_index > %s;
            """, (new_track_db_id, original_track_db_id, self.extract_frame_index(split_frame_index)))
        
            print(f"Nombre de prédictions déplacées : {cur.rowcount}")
            # Vérifier que des prédictions ont bien été déplacées
            rows_updated = cur.rowcount
            if rows_updated == 0:
                # Si aucune prédiction n'est déplacée, on annule tout pour ne pas créer un track vide
                conn.rollback()
                raise ValueError("Aucune prédiction trouvée à partir de cette frame. Scission annulée.")

            # 5. Marquer le track original comme modifié manuellement
            cur.execute("""
                UPDATE tracks SET changed = TRUE WHERE id = %s;
            """, (original_track_db_id,))
            
            # Valider la transaction complète
            conn.commit()
            return new_track_db_id

        except Exception as e:
            # En cas d'erreur à n'importe quelle étape, on annule TOUTES les modifications
            conn.rollback()
            raise e
        finally:
            cur.close()
            conn.close()

    def merge_tracks(self, track_db_id1: int, track_db_id2: int) -> bool:
        """
        Fusionne deux tracks. Le track_db_id2 est fusionné dans le track_db_id1.
        Toutes les prédictions de track_db_id2 sont transférées à track_db_id1.
        Le track_db_id2 est ensuite supprimé.

        Args:
            track_db_id1 (int): L'ID du track qui sera conservé (destination).
            track_db_id2 (int): L'ID du track qui sera fusionné et supprimé (source).

        Returns:
            bool: True si la fusion a réussi, False sinon.
        """
        if track_db_id1 == track_db_id2:
            raise ValueError("Les IDs des tracks à fusionner doivent être différents.")

        conn = self.get_connection()
        cur = conn.cursor()

        try:
            # 1. Vérifier que les deux tracks existent et appartiennent à la même vidéo
            cur.execute("""
                SELECT video_id FROM tracks WHERE id = %s OR id = %s;
            """, (track_db_id1, track_db_id2))
            
            video_ids = cur.fetchall()
            if len(video_ids) != 2:
                raise ValueError("Un ou les deux tracks n'existent pas.")
            
            if video_ids[0][0] != video_ids[1][0]:
                raise ValueError("Les deux tracks n'appartiennent pas à la même vidéo.")

            # 2. Transférer toutes les prédictions du track2 vers le track1
            cur.execute("""
                UPDATE predictions
                SET track_id = %s
                WHERE track_id = %s;
            """, (track_db_id1, track_db_id2))
            
            print(f"Nombre de prédictions transférées de {track_db_id2} vers {track_db_id1}: {cur.rowcount}")

            # 3. Supprimer le track2, qui est maintenant vide
            cur.execute("""
                DELETE FROM tracks WHERE id = %s;
            """, (track_db_id2,))
            
            print(f"Track {track_db_id2} supprimé.")

            # 4. Marquer le track1 comme ayant été modifié
            cur.execute("""
                UPDATE tracks SET changed = TRUE WHERE id = %s;
            """, (track_db_id1,))

            conn.commit()
            return True

        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
            conn.close()   

    def get_verified_video_data_by_filename(self, filename: str) -> TrackingData:
        """
        Reconstruit le JSON de tracking complet pour une vidéo donnée,
        incluant uniquement les tracks marqués comme 'verified'.
        """
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            query = """
                SELECT
                    t.track_id_json, t.role, t.jersey, t.team,
                    p.frame_index, p.x_pitch, p.y_pitch,
                    p.bbox_image_x, p.bbox_image_y, p.bbox_image_w, p.bbox_image_h, t.id, t.changed, t.verified
                FROM predictions p
                JOIN tracks t ON p.track_id = t.id
                JOIN videos v ON t.video_id = v.id
                WHERE v.filename = %s AND t.verified = TRUE
                ORDER BY p.frame_index ASC;
            """
            cur.execute(query, (filename,))
            rows = cur.fetchall()

            predictions: List[Prediction] = []
            for r in rows:
                pred: Prediction = {
                    "id": r[11], "track_id": r[0], "video_id": filename, "image_id": f"frame_{r[4]}",
                    "attributes": {"role": r[1], "jersey": r[2], "team": r[3]},
                    "bbox_pitch": {"x_bottom_middle": r[5], "y_bottom_middle": r[6]},
                    "bbox_image": {"x": r[7], "y": r[8], "w": r[9], "h": r[10]},
                    "changed": r[12], "verified": r[13]
                }
                predictions.append(pred)

            return {"predictions": predictions}
        finally:
            cur.close()
            conn.close()

    def get_verified_predictions_for_user(self, user_id: int) -> Dict[str, List[Prediction]]:
        """
        Récupère TOUTES les prédictions vérifiées d'un utilisateur, regroupées par
        nom de vidéo. Utilisé par l'overfitting "par utilisateur" : on fine-tune
        le modèle sur l'ensemble des données vérifiées de l'user, pas seulement
        sur le match sélectionné.

        image_id est reconstruit au format `3<filename><frame:06d>` pour que
        fineTune.py retrouve le numéro de frame via image_id[-6:].
        """
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            cur.execute("""
                SELECT v.filename, t.track_id_json, t.role, t.jersey, t.team,
                       p.frame_index, p.bbox_image_x, p.bbox_image_y,
                       p.bbox_image_w, p.bbox_image_h
                FROM predictions p
                JOIN tracks t ON p.track_id = t.id
                JOIN videos v ON t.video_id = v.id
                WHERE v.user_id = %s AND t.verified = TRUE
                ORDER BY v.filename, p.frame_index ASC;
            """, (user_id,))
            rows = cur.fetchall()

            grouped: Dict[str, List[Prediction]] = {}
            for r in rows:
                filename = r[0]
                pred = {
                    "track_id":  r[1],
                    "video_id":  filename,
                    "image_id":  f"3{filename}{str(r[5]).zfill(6)}",
                    "attributes": {"role": r[2], "jersey": r[3], "team": r[4]},
                    "bbox_image": {"x": r[6], "y": r[7], "w": r[8], "h": r[9]},
                }
                grouped.setdefault(filename, []).append(pred)
            return grouped
        finally:
            cur.close()
            conn.close()
                    