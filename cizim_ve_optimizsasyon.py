import cv2
import numpy as np
import time
import sys
from ultralytics import YOLO
import supervision as sv

video_yolu= r"C:\Users\genco\Desktop\smart office\açi4.mp4"
model_yolu=r"C:\Users\genco\Desktop\smart office\yolov8l.pt"

esik=0.5

alan=[] #bölgelerimizin ismi
bolge_noktalar=[]
fare_koordinat=(0,0)

cizim=False
zamanlayici={}

def Alan(nokta,noktalar):
    pts=np.array(noktalar,np.int32)
    x1,y1,x2,y2=map(int,nokta)

    bolge_noktalari=[
        (x1,y1),(x2,y2),(x2,y1),(x1,y2),#uc noktalar
        ((x1+x2)//2,(y1+y2)//2) #merkez ondalıklı olmaz
    ]
    for personel in bolge_noktalari :
       if (cv2.pointPolygonTest (pts,personel,False))>=0:#bize sadece içerde olup olmadıgını söylesi
           return True
    return False    

def fare_cevirici(x,y,noktalar):
    nokta_pts=np.array(noktalar,np.int32)
    return cv2.pointPolygonTest(nokta_pts,(int(x),int(y)),False)>=0

def fare_islemleri(event,x,y,flag,param):
    global bolge_noktalar,cizim,fare_koordinat,alan,zamanlayici
    fare_koordinat=(x,y)#tupleyi güncelle

    if (event==cv2.EVENT_LBUTTONDOWN):
        if(flag & cv2.EVENT_FLAG_SHIFTKEY):
            deleted=False #silme yok
            for i in range(len(alan)-1,-1,-1):
                if fare_cevirici(x,y,alan[i]["noktalar"]):
                    silinen=alan[i]["isim"]
                    print(f"Bolge Silindi:{silinen}")
                    if(silinen in zamanlayici):
                        del zamanlayici[silinen]
                    del alan[i]
                    deleted=True
                    break
            if(not deleted):
                print("Silinecek bolge yok")
        else:
            bolge_noktalar.append((x,y))
            cizim=True

    elif (event==cv2.EVENT_MOUSEMOVE):
        fare_koordinat=(x,y)

    elif (event ==cv2.EVENT_RBUTTONDOWN):
        if(len(bolge_noktalar)>=3):
            try:
                isim=input("Bolgeye Isım veriniz: ").strip()
            except: isim="ALAN"
            if isim =="": isim = "ALAN"

            try:
                kac_kisi=input(f"{isim} alanında Kac kısı olacak: ").strip()
                kapasite=int(kac_kisi) if kac_kisi != "" else 0
            except:
                kapasite=0
            alan.append({
                "isim":isim,
                "kapasite":kapasite,
                "noktalar":bolge_noktalar.copy(),
                "id":set()
            })         
            zamanlayici[isim]=None
            print(f"Bolge Eklendi:{isim} Kapasite:{kapasite}")
        else:
            if(len(bolge_noktalar)>0):
                print("Bolge Olusturmak için en az 3 nokta gerekli")
        bolge_noktalar.clear()
        cizim=False
    
    elif event ==cv2.EVENT_LBUTTONDBLCLK:
        if(len(bolge_noktalar)>0):
            bolge_noktalar.pop()

def polygon_d0ldur(frame,isaret,renk):
    overlay=frame.copy()
    nokta_array=np.array(isaret,np.int32)
    cv2.fillPoly(overlay,[nokta_array],renk)
    frame=cv2.addWeighted(overlay,0.35,frame,0.65,0)
    cv2.polylines(frame,[nokta_array],True,renk,2,lineType=cv2.LINE_AA)
    return frame

def main():
    print("----Akilli Ofis----")
    print("Sol Tık Yeni Node olustur | Sag Tık Kaydet | Shift+sol SİL")

    try :
        model=YOLO(model_yolu)
        tracker=sv.ByteTrack()
    except Exception as e:
        print(f"Model Çağrılmadi: {e}")
        sys.exit(1)

    cap=cv2.VideoCapture(video_yolu)
    pencere_Ismi="Akilli Ofis"
    if(not cap.isOpened()):
        print("Video Yüklenemedi")
        sys.exit()

    cv2.namedWindow(pencere_Ismi,cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(pencere_Ismi,fare_islemleri) # HATA BURADAYDI: fare_islemleri olmalı

    person_detec=sv.BoxAnnotator()
    yazi_annotator=sv.LabelAnnotator()

    while True:
        ret,frame=cap.read()
        if not ret:
            print("Frame Yüklenemedi")
            break

        results=model(frame,verbose=False,imgsz=640)[0]

        try:
            xyxy=results.boxes.xyxy.cpu().numpy()
            conf=results.boxes.conf.cpu().numpy()
            cls=results.boxes.cls.cpu().numpy()
        except :
            xyxy=np.zeros((0,4)); conf=np.zeros((0,));cls=np.zeros((0,))

        maske=(cls==0) & (conf>= esik)#sadece insanları
        xyxy=xyxy[maske]
        conf=conf[maske] #conf değerlerini güncelle

        detections=sv.Detections( # sv.Detection değil sv.Detections
            xyxy=xyxy,confidence=conf,class_id=np.zeros(len(xyxy),int)
        )
        detections=tracker.update_with_detections(detections)#trancektion takibe devam

        for bolge in alan:
            bolge["id"].clear()#alanı temizle ve tekrar bak bakalım

        tracker_id=getattr(detections,"tracker_id",None)
        if tracker_id is None : tracker_id=[None]*len(detections.xyxy)
        
        for kutu, t_id in zip(detections.xyxy,tracker_id):
            if t_id is None : continue
            for bolge in alan:
                if Alan(kutu,bolge["noktalar"]): #  fonksiyon olan Alan çağrıldı
                    bolge["id"].add(int(t_id))

        
        if (len(bolge_noktalar)>0):
            if len(bolge_noktalar)>1:
                cv2.polylines(frame,[np.array(bolge_noktalar,np.int32)],False,(255,255,0),2)
            cv2.line(frame,tuple(bolge_noktalar[-1]),fare_koordinat,(200,200,0),1)
        
        suAn=time.time()
        for bolge in alan:
            isim=bolge["isim"]
            mevcut_personel=len(bolge["id"])
            hedef_sayisi=bolge["kapasite"]
            nokta=bolge["noktalar"]

            if isim not in zamanlayici:
                zamanlayici[isim]=None

            YESIL=(0,255,0); KIRMIZI=(0,0,255); SARI=(0,255,255)
            genel_durum=YESIL
            durum_yazisi=""

            if mevcut_personel < hedef_sayisi :
                if zamanlayici[isim] is None:
                    zamanlayici[isim]=suAn
                gecen_zaman=suAn-zamanlayici[isim]
                kalan=max(0,155-gecen_zaman)
                if kalan==0:
                    genel_durum=KIRMIZI
                    durum_yazisi="Eksik Personel"
                else:
                    genel_durum=SARI
                    durum_yazisi=f"Eksik ({kalan:.1f}s)"
            else:
                zamanlayici[isim]=None

            frame=polygon_d0ldur(frame,nokta,genel_durum)
            
            # Yazı Yazma
            pts_array=np.array(nokta)
            mx=int(pts_array[:,0].mean()); my=int(pts_array[:,1].mean())
            etiket=f"{isim}: {mevcut_personel}/{hedef_sayisi} | {durum_yazisi}"
            (w,h),_=cv2.getTextSize(etiket,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
            cv2.rectangle(frame, (mx-10, my-25), (mx + w + 10, my + 10), (0,0,0), -1)
            cv2.putText(frame, etiket, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        try:
            frame=person_detec.annotate(frame,detections)
        except: pass

        cv2.imshow(pencere_Ismi,frame)
        key=cv2.waitKey(1) & 0xFF # waitkey -> waitKey

        if key == ord("q"): break
        elif key ==ord("c"): bolge_noktalar.clear(); cizim=False
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ =="__main__":
    main()