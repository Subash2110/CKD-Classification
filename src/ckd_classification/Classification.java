/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */ 

package ckd_classification;
import java.util.Random;
import java.awt.BorderLayout;
import java.text.DecimalFormat;
import weka.core.Instances;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.lazy.KStar;
import weka.classifiers.functions.MultilayerPerceptron;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.SMO;
import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.gui.treevisualizer.PlaceNode2;
import weka.gui.treevisualizer.TreeVisualizer;
/**
 *
 * @author admin
 */
public class Classification 
{
    DecimalFormat df=new DecimalFormat("#.###");
    
    public String NBCls(Instances data)
    {
        String res="";
        try
        {
            data.setClassIndex(data.numAttributes() - 1);
            NaiveBayes nb=new NaiveBayes();
            nb.buildClassifier(data);
            
            Random rand1 = new Random(1);  // using seed = 1
            int folds = 10;
            
            Evaluation eval2 = new Evaluation(data);                       
            eval2.crossValidateModel(nb, data, folds, rand1);
 
            double pre=eval2.weightedPrecision();
            double rec=eval2.weightedRecall();
            double fmes=eval2.weightedFMeasure();
            
            double cr2=eval2.correct();
            double ncr2=eval2.incorrect();
            
            double acc2=(double)cr2/(double)(ncr2+cr2);
            acc2=acc2*100;
            
            res=df.format(acc2)+"#"+df.format(pre)+"#"+df.format(rec)+"#"+df.format(fmes);
            
        }
        catch(Exception e)
        {
            e.printStackTrace();
        }
                    
        return res;
    }
    
    public String DSCls(Instances data)
    {
        String res="";
        try
        {
            data.setClassIndex(data.numAttributes() - 1);
            J48 tree=new J48();
            tree.buildClassifier(data);
            
           /*  final javax.swing.JFrame jf = new javax.swing.JFrame("Decision Tree ");
            jf.setSize(500,400);
            jf.getContentPane().setLayout(new BorderLayout());
            TreeVisualizer tv = new TreeVisualizer(null,tree.graph(), new PlaceNode2());
            jf.getContentPane().add(tv, BorderLayout.CENTER);
            jf.addWindowListener(new java.awt.event.WindowAdapter() 
            {
                public void windowClosing(java.awt.event.WindowEvent e) 
                {
                    jf.dispose();
                }
            });

            jf.setVisible(true);
            tv.fitToScreen();*/
            
            Evaluation eval1 = new Evaluation(data);
                       
            Random rand1 = new Random(1);  // using seed = 1
            int folds = 10;
            eval1.crossValidateModel(tree, data, folds, rand1);
            
            double pre=eval1.weightedPrecision();
            double rec=eval1.weightedRecall();
            double fmes=eval1.weightedFMeasure();
                
            double cr1=eval1.correct();
            double ncr1=eval1.incorrect();
            
            double acc1=(double)cr1/(double)(ncr1+cr1);
            acc1=acc1*100;
            res=df.format(acc1)+"#"+df.format(pre)+"#"+df.format(rec)+"#"+df.format(fmes);
        }
        catch(Exception e)
        {
            e.printStackTrace();
        }
        return res;
    }
    
    public String KSCls(Instances data)
    {
        String res="";
        try
        {
            data.setClassIndex(data.numAttributes() - 1);
            //MultilayerPerceptron mp=new MultilayerPerceptron();
            KStar mp=new KStar();
            mp.buildClassifier(data);
            
             Random rand1 = new Random(1);  // using seed = 1
            int folds = 10;
            
            Evaluation eval2 = new Evaluation(data);                       
            eval2.crossValidateModel(mp, data, folds, rand1);
 
            double pre=eval2.weightedPrecision();
            double rec=eval2.weightedRecall();
            double fmes=eval2.weightedFMeasure();
            
            double cr2=eval2.correct();
            double ncr2=eval2.incorrect();
            
            double acc2=(double)cr2/(double)(ncr2+cr2);
            acc2=acc2*100;
            
            res=df.format(acc2)+"#"+df.format(pre)+"#"+df.format(rec)+"#"+df.format(fmes);
        }
        catch(Exception e)
        {
            e.printStackTrace();
        }
        return res;
    }
    
    public String LogCls(Instances data)
    {
        String res="";
        try
        {
            data.setClassIndex(data.numAttributes() - 1);
            Logistic log=new Logistic();
            log.buildClassifier(data);
            
            Random rand1 = new Random(1);  
            int folds = 10;
            
            Evaluation eval2 = new Evaluation(data);                       
            eval2.crossValidateModel(log, data, folds, rand1);
 
            double pre=eval2.weightedPrecision();
            double rec=eval2.weightedRecall();
            double fmes=eval2.weightedFMeasure();
            
            double cr2=eval2.correct();
            double ncr2=eval2.incorrect();
            
            double acc2=(double)cr2/(double)(ncr2+cr2);
            acc2=acc2*100;
            
            res=df.format(acc2)+"#"+df.format(pre)+"#"+df.format(rec)+"#"+df.format(fmes);
        }
        catch(Exception e)
        {
            e.printStackTrace();
        }
        return res;
    }
    
    public String SVMCls(Instances data)
    {
        String res="";
        try
        {
            data.setClassIndex(data.numAttributes() - 1);
            SMO sm=new SMO();
            sm.buildClassifier(data);
            
             Random rand1 = new Random(1);  // using seed = 1
            int folds = 10;
            
            Evaluation eval2 = new Evaluation(data);                       
            eval2.crossValidateModel(sm, data, folds, rand1);

            double pre=eval2.weightedPrecision();
            double rec=eval2.weightedRecall();
            double fmes=eval2.weightedFMeasure();
            
            double cr2=eval2.correct();
            double ncr2=eval2.incorrect();
            
            double acc2=(double)cr2/(double)(ncr2+cr2);
            acc2=acc2*100;
            
            res=df.format(acc2)+"#"+df.format(pre)+"#"+df.format(rec)+"#"+df.format(fmes);
        }
        catch(Exception e)
        {
            e.printStackTrace();
        }
        return res;
    }
    
}
