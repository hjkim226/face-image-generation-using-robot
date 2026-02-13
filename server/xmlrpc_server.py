# xy_xmlrpc_server.py
from xmlrpc.server import SimpleXMLRPCServer
from xmlrpc.server import SimpleXMLRPCRequestHandler

class XYServer:
    def __init__(self):
        self.points = []        # [(x, y), ...]
        self.index = 0          # 다음에 줄 포인트 인덱스
        self.triggers = {}      # {"points_ready": True, ...}
        self.origin = (0.0, 0.0, 0.0)

    # ----- 포인트 관련 메서드 -----
    def clear_points(self):
        """포인트 리스트 초기화"""
        self.points = []
        self.index = 0
        return True

    def add_points(self, points):
        """
        points: [[x, y], [x, y], ...] 또는 [(x, y), ...]
        XML-RPC를 통해 list of list/tuple 형태로 넘어옴.
        """
        for p in points:
            if len(p) != 3:
                continue
            x, y, z = float(p[0]), float(p[1]), float(p[2]) 
            self.points.append((x, y, z))
        return len(self.points)

    def get_next_point(self):
        """
        다음 포인트 하나를 반환.
        포인트가 더 없으면 [False, 0.0, 0.0, 0.0]
        있으면 [True, x, y, z]
        """
        if self.index >= len(self.points):
            return [False, 0.0, 0.0, 0.0]

        x, y, z = self.points[self.index]
        self.index += 1
        return [True, float(x), float(y), float(z)]
    
    def _shift_points(self, new_x, new_y, new_z=0.0):
        new_x = float(new_x) 
        new_y = float(new_y)
        new_z = float(new_z) 

        old_x, old_y, old_z = self.origin
        dx = new_x - old_x
        dy = new_y - old_y
        dz = new_z - old_z

        new_points = []
        for (x, y, z) in self.points:
            new_points.append((x + dx, y + dy, z + dz))
        
        self.points = new_points
        self.index = 0
        return len(self.points)
    
    def set_origin(self, x, y, z):
        """
        Sets the origin to the given (x, y, z) coordinates.
        Returns True to indicate success.
        """
        self.origin = (float(x), float(y), float(z))
        return True
    def move_to_new_origin(self, new_x, new_y, new_z=0.0):
        self._shift_points(new_x, new_y, new_z)
        self.set_origin(new_x, new_y, new_z)
        return len(self.points)

    # ----- 트리거 관련 메서드 -----
    def set_trigger(self, name, value):
        """트리거를 True/False 로 설정"""
        self.triggers[str(name)] = bool(value)
        return True

    def get_trigger(self, name):
        """트리거 값 조회 (없으면 False)"""
        return bool(self.triggers.get(str(name), False))

    def get_status(self):
        """디버깅/모니터링용 상태 정보"""
        return {
            "num_points": len(self.points),
            "current_index": self.index,
            "remaining": max(len(self.points) - self.index, 0),
            "triggers": self.triggers,
        }
    
    def get_all_points(self):
        # XML-RPC가 list-of-list 를 잘 처리하니까 그대로 리턴
        print(len(self.points))
        return [[float(x), float(y), float(z)] for (x, y, z) in self.points]

def main():
    host = "192.168.100.202"
    port = 8000

    server = SimpleXMLRPCServer((host, port), allow_none=True)
    server.register_introspection_functions()

    xy_server = XYServer()
    server.register_instance(xy_server)

    print(f"[XY XML-RPC] {host}:{port} 에서 대기 중...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("서버 종료")

if __name__ == "__main__":
    main()
