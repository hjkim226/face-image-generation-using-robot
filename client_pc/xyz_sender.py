# client_xy_sender.py
from xmlrpc.client import ServerProxy
import csv
import json
import os

SERVER_URL = "http://192.168.100.202:8000/"   # XML-RPC 서버(②) 주소

class Client_PC:
    def __init__(self, server_url=SERVER_URL):
        """XML-RPC 서버에 연결"""
        self.server_url = server_url
        self.proxy = ServerProxy(server_url, allow_none=True)
        self.data_dir = ""
    
    @staticmethod
    def load_xy_from_csv(path):
        """
        CSV에서 x,y 또는 dx,dy 형식의 두 컬럼을 읽어 (x, y) 리스트로 반환.
        첫 줄이 헤더(x,y / dx,dy 등)면 자동으로 건너뜀.
        """
        points = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            first = next(reader, None)
            # 첫 줄이 헤더인지 대충 체크
            print(first)
            if first and any(h.lower() in ("x", "y") for h in first):
                # 헤더였다 → 데이터는 그 다음 줄부터
                pass
            else:
                # 헤더가 아니라 데이터였다
                if first and len(first) >= 2:
                    try:
                        x = float(first[0]); y = float(first[1])
                        points.append((x, y))
                    except Exception:
                        pass

            for row in reader:
                if len(row) < 2:
                    continue
                try:
                    x = float(row[0])
                    y = float(row[1])
                except ValueError:
                    continue
                points.append((x, y))
        return points

    @staticmethod
    def load_xyz_from_json(path):
        """
        JSON 파일에서 waypoints 배열을 읽어 (x, y, z) 리스트로 반환.
        coordinates.json 형식의 waypoints에서 x, y, z 값을 추출.
        """
        points = []
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            # waypoints 배열이 있는지 확인
            if "waypoints" in data and isinstance(data["waypoints"], list):
                for waypoint in data["waypoints"]:
                    # x, y, z가 모두 있는지 확인
                    if "x" in waypoint and "y" in waypoint and "z" in waypoint:
                        try:
                            x = float(waypoint["x"])
                            y = float(waypoint["y"])
                            z = float(waypoint["z"])
                            points.append((x, y, z))
                        except (ValueError, TypeError):
                            continue
            else:
                print(f"Warning: 'waypoints' 배열을 찾을 수 없습니다.")
        return points
    
    def get_data_dir(self):
        """
        현재 설정된 data 디렉토리 경로를 반환.
        설정되지 않았으면 기본 경로를 설정하고 반환.
        """
        if self.data_dir == "./":
            self.set_data_dir()  # 기본 경로로 설정
        return self.data_dir

    def set_data_dir(self, path=None):
        """
        data 디렉토리 경로를 설정.
        
        Args:
            path: 설정할 경로. None이거나 빈 문자열이면 기본 경로 사용
                  (현재 경로의 상위 폴더/data)
        """
        if path is None or path == "":
            # 기본 경로: 현재 경로의 상위 폴더로 갔다가 data 폴더
            current_dir = os.getcwd()
            data_dir = os.path.abspath(os.path.join('..', 'data'))
            self.data_dir = data_dir
        else:
            # 사용자가 지정한 경로 사용
            self.data_dir = os.path.abspath(path)
        


    # ----- 서버 통신 메서드 -----
    def get_status(self):
        """서버 상태 조회"""
        return self.proxy.get_status()
    
    def get_trigger(self, name):
        """트리거 값 조회"""
        return self.proxy.get_trigger(name)
    
    def set_trigger(self, name, value):
        """트리거 설정"""
        return self.proxy.set_trigger(name, value)
    
    def clear_points(self):
        """서버의 포인트 리스트 초기화"""
        return self.proxy.clear_points()
    
    def add_points(self, points):
        """
        서버에 포인트 추가
        points: [(x, y, z), ...] 또는 [[x, y, z], ...] 형식
        """
        return self.proxy.add_points(points)
    
    def get_all_points(self):
        """서버에 저장된 모든 포인트 조회"""
        return self.proxy.get_all_points()
    
    def upload_points_from_json(self, json_path):
        """
        JSON 파일에서 포인트를 읽어 서버에 업로드
        """
        points = self.load_xyz_from_json(json_path)
        self.clear_points()
        added = self.add_points(points)
        print(f"{json_path} 에서 {len(points)} 개의 포인트를 읽었습니다.")
        print(f"서버에 총 {added} 개의 포인트가 저장되었습니다.")
        return added


def main():
    """사용 예시"""
    # 클라이언트 생성
    client = Client_PC()
    
    # 서버 상태 확인
    status = client.get_status()
    print("서버 상태:", status)
    
    # 트리거 테스트
    print("get trigger:", client.get_trigger("test"))
    print("set trigger:", client.set_trigger("test", True))
    
    # # JSON 파일에서 포인트 로드 및 업로드
    # data_path = client.get_data_dir()
    # json_path = os.path.join(data_path, "coordinates.json")
    
    # if os.path.exists(json_path):
    #     client.upload_points_from_json(json_path)
        
    #     # 업로드된 포인트 확인
    #     all_points = client.get_all_points()
    #     print(f"총 {len(all_points)} 개의 포인트가 서버에 저장되어 있습니다.")
    # else:
    #     print(f"파일을 찾을 수 없습니다: {json_path}")


if __name__ == "__main__":
    main()
