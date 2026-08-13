const fs=require("fs");
const gbPredict=require("./predict.js");
const M=JSON.parse(fs.readFileSync("model.json","utf8"));
const cases=[[[270,73,54,162,6,1050,780,28],"51.6670"],[[139,209,0,192,0,1047,807,3],"7.8718"],[[540,0,0,162,2.5,1040,676,28],"77.1827"]];
let ok=true;
for(const [row,want] of cases){const got=gbPredict(M,row).toFixed(4);const pass=got===want;ok=ok&&pass;console.log((pass?"PASS":"FAIL")+" "+got+" (expected "+want+")");}
process.exit(ok?0:1);
