// Paste into script.google.com and Run: creates the survey form and logs its link.
function createForm(){
  const f = FormApp.create('Campus food ordering survey');
  const mc = (q,c) => f.addMultipleChoiceItem().setTitle(q).setChoiceValues(c).setRequired(true);
  mc('Food delivery orders per week?', ['0','1-2','3-5','6+']);
  mc('Have you dropped an order because of fees?', ['Yes','No']);
  mc('Would you wait for a fixed slot to pay less delivery?', ['Yes','No']);
  mc('Best slot?', ['8:00 pm','9:30 pm','11:00 pm','None']);
  f.addParagraphTextItem().setTitle('What annoys you most about ordering on campus?');
  Logger.log(f.getPublishedUrl());
}
