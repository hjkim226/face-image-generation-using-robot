const ProgramNodeContribution = require('rodix_api').ProgramNodeContribution;
const xmlrpc = require('./interfaces/xmlrpc');
let xmlrpcURL = 'http://127.0.0.1:8000/'; // local
xmlrpcURL = 'http//192.168.100.110:8000/'; // HCR5

class Drawing_PluginProgramNodeContribution extends ProgramNodeContribution {
    constructor(rodiAPI, dataModel){
        super();
        this.rodiAPI = rodiAPI;
        this.dataModel = dataModel;
        this.robotModel = rodiAPI.getRobotModel();
        this.uiHandler = rodiAPI.getUIHandler();
        this.components = this.uiHandler.getAllUIComponents();
        this.commandModel = rodiAPI.getCommandModel();
        this.console = rodiAPI.getUserInteraction().Console;
        
        this.xmlrpcClient = new xmlrpc(xmlrpcURL);

    }
    initializeNode(thisNode, callback) {
        callback(null, thisNode);
    }
    rpcGetAllPoints() {
        let _this_ = this;
        return new Promise((resolve, reject) => {
            _this_.xmlrpcClient.rpcGetAllPoints((err, rst) => {
            if (err) {
                reject(rst);
            } else {
                resolve(rst);
            }
            });
        });
    }

    computePoseListFromPoints() {
        const base = this.dataModel.get("basePose",{});
        const points = this.dataModel.get("points",[]);

        let cumDx = 0;
        let cumDy = 0;
        let cumDz = 0;
        const poseList = [];

        for (let i = 0; i < points.length; i++) {
            const p = points[i];
            if (!Array.isArray(p) || p.length < 3) {
                continue;
            }

            // const dx = Number(p[0]) || 0;
            // const dy = Number(p[1]) || 0;
            // const dz = Number(p[1]) || 0;

            // // 누적합
            // cumDx += dx;
            // cumDy += dy;
            // cumDz += dz;

            const X = Number(p[0]) || 0;
            const Y = Number(p[1]) || 0;
            const Z = Number(p[2]) || 0;


            const pose = {
                x: X,
                y: Y,
                z: Z,
                rx: base.rx,
                ry: base.ry,
                rz: base.rz
            };

            poseList.push(pose);
        }

        this.dataModel.set("poseList",poseList);
        this.console.log('poseList = ', this.dataModel.get("poseList"));
    }
    round2(num) {
        return Math.round(num * 100) / 100;
    }
    roundPose(pose) {
        this.console.log("pose : ",pose);
        return {
            x: this.round2(pose.x),
            y: this.round2(pose.y),
            z: this.round2(pose.z),
            rx: this.round2(pose.rx),
            ry: this.round2(pose.ry),
            rz: this.round2(pose.rz)
        };
    }
    
    openView(){

    }

    closeView(){

    }
    generateScript(enterWriter, exitWriter){
        let basePose = this.robotModel.getCurrentFlangePosition();
        basePose = this.roundPose(basePose);
        this.dataModel.set("basePose",basePose);
        this.console.log("current Pose : ", basePose);

        this.xmlrpcClient.rpcGetStatus((err, value) => {
            if (err) {
                this.console.error(err);
            } else {
                this.console.log(value);
            }
            });

        // 포인트 가져와서 dataModel.points에 넣고, 바로 poseList 계산
        this.rpcGetAllPoints().then(points => {
            this.dataModel.set("points",points);
            this.console.log('points = ', this.dataModel.get("points"));
            
            // 여기서 누적 연산으로 poseList 생성
            this.computePoseListFromPoints();
        });
        
        const poses = this.dataModel.get("poseList");
        
        poses.forEach(p => {
            // exclude logging
            // this.console.log(p);
            enterWriter.appendLine('moveLinear("flange",' + JSON.stringify(p) + ', 1000, 2000);', data => {
                // this.console.log("Moved");
            })
        }); 
        
    }
    
    isDefined(){
        return true;
    }
}

module.exports = Drawing_PluginProgramNodeContribution;