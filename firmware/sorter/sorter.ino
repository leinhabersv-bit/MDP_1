/* Smart Waste Segregator | Uno R3 | nonblocking controller
 * Calibrate all angles and IR polarity with EEE BEFORE enabling.
 * External regulated 5V servo supply; common ground; never backfeed Uno.
 */
#include <Servo.h>
#include <string.h>
#include <ctype.h>
const bool CALIBRATED = false; // Change only after physical verification.
const byte IR_PIN=2, PROBE_PIN=A0, SELECT_PIN=9, GATE_PIN=10;
const byte IR_ACTIVE=LOW; // VERIFY actual module polarity
const byte ANGLES[5]={25,55,85,115,145}; // placeholders, not calibrated
const byte GATE_CLOSED=25, GATE_OPEN=90; // placeholders
const unsigned long STABLE_MS=250, AIM_MS=650, DROP_MS=650, CLOSE_MS=450;
const unsigned long VISION_TIMEOUT=12000, CLEAR_TIMEOUT=20000;
const char* bins[]={"WET","PLASTIC","PAPER","METAL","REJECT"};
Servo selector, gate;
enum State {DISARMED,READY,STABILIZE,WAIT_SORT,AIM,DROP,CLOSE_GATE,WAIT_CLEAR,FAULT};
State state=DISARMED;
char session[33]="", buffer[100]; byte used=0; bool overflow=false;
unsigned long cycle=0, since=0, clearSince=0; byte target=0;
bool occupied(){return digitalRead(IR_PIN)==IR_ACTIVE;}
void transition(State s){state=s; since=millis(); clearSince=0;}
bool elapsed(unsigned long ms){return millis()-since>=ms;}
void prefix(const char* kind){Serial.print(kind); Serial.print(','); Serial.print(session);}
void simple(const char* kind){prefix(kind); Serial.println();}
void withCycle(const char* kind){prefix(kind); Serial.print(','); Serial.print(cycle);}
void fault(const char* why, unsigned long id){
  if(CALIBRATED && gate.attached()) gate.write(GATE_CLOSED);
  transition(FAULT); prefix("ERR"); Serial.print(','); Serial.print(id); Serial.print(','); Serial.println(why);
}
bool safeToken(const char* s){if(!s || !*s || strlen(s)>32)return false; for(;*s;s++)if(!isalnum(*s)&&*s!='_'&&*s!='-')return false; return true;}
void handle(char* line){
  char* parts[5]; byte n=0; char* save; char* t=strtok_r(line,",",&save);
  while(t&&n<5){parts[n++]=t;t=strtok_r(NULL,",",&save);} if(t||n<2)return;
  for(byte i=0;i<n;i++)if(!safeToken(parts[i]))return;
  if(!strcmp(parts[0],"SYNC") && n==2){
    if(state==AIM||state==DROP||state==CLOSE_GATE||state==WAIT_SORT||state==STABILIZE)return;
    strncpy(session,parts[1],32);session[32]=0;cycle=0;
    if(!CALIBRATED){fault("NOT_CALIBRATED",0);return;}
    gate.write(GATE_CLOSED);
    if(occupied()){fault("CLEAR_TRAY_FIRST",0);return;}
    transition(READY);simple("READY");return;
  }
  if(strcmp(parts[1],session)||!*session)return;
  if(!strcmp(parts[0],"STOP")&&n==2){fault("STOPPED",cycle);return;}
  if(strcmp(parts[0],"SORT")||n!=4||state!=WAIT_SORT)return;
  char id[12];ultoa(cycle,id,10); if(strcmp(parts[2],id))return;
  int index=-1;for(byte i=0;i<5;i++)if(!strcmp(parts[3],bins[i]))index=i;
  if(index<0){fault("BAD_DESTINATION",cycle);return;}
  if(!occupied()){fault("ITEM_REMOVED",cycle);return;}
  target=index; selector.write(ANGLES[target]);transition(AIM);withCycle("ACK");Serial.println();
}
void setup(){
  pinMode(IR_PIN,INPUT);Serial.begin(115200);
  if(CALIBRATED){gate.write(GATE_CLOSED);gate.attach(GATE_PIN);selector.write(ANGLES[4]);selector.attach(SELECT_PIN);}
  Serial.println("BOOT");
}
void loop(){
  while(Serial.available()){
    char c=Serial.read();if(c=='\r')continue;
    if(c=='\n'){if(!overflow && used){buffer[used]=0;handle(buffer);}used=0;overflow=false;}
    else if(used<sizeof(buffer)-1&&!overflow)buffer[used++]=c;else overflow=true;
  }
  switch(state){
    case READY: if(occupied())transition(STABILIZE);break;
    case STABILIZE:
      if(!occupied())transition(READY);
      else if(elapsed(STABLE_MS)){
        cycle++; unsigned int sum=0;for(byte i=0;i<8;i++)sum+=analogRead(PROBE_PIN);
        transition(WAIT_SORT);withCycle("ITEM");Serial.print(',');Serial.println(sum/8);
      }break;
    case WAIT_SORT: if(!occupied())fault("ITEM_REMOVED",cycle);else if(elapsed(VISION_TIMEOUT))fault("VISION_TIMEOUT",cycle);break;
    case AIM: if(!occupied())fault("ITEM_REMOVED",cycle);else if(elapsed(AIM_MS)){gate.write(GATE_OPEN);transition(DROP);}break;
    case DROP: if(elapsed(DROP_MS)){gate.write(GATE_CLOSED);transition(CLOSE_GATE);}break;
    case CLOSE_GATE: if(elapsed(CLOSE_MS)){withCycle("DONE");Serial.print(',');Serial.println(bins[target]);transition(WAIT_CLEAR);}break;
    case WAIT_CLEAR:
      if(occupied())clearSince=0;else if(!clearSince)clearSince=millis();else if(millis()-clearSince>=STABLE_MS){transition(READY);simple("CLEAR");}
      if(state==WAIT_CLEAR&&elapsed(CLEAR_TIMEOUT))fault("CLEAR_TIMEOUT",cycle);break;
    default:break;
  }
}
